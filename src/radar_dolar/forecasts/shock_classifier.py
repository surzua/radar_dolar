"""Clasificadores probabilísticos de eventos de shock (``|retorno a h obs.| > umbral``).

Implementa tres modelos comparables en igualdad de condiciones temporales:
1. ``empirical_shock_rate``: tasa histórica móvil en ventana de 252 obs. maduras (benchmark).
2. ``logistic_shock_calibrated``: regresión logística regularizada sobre variables causales.
3. ``lgbm_shock_calibrated``: LightGBM binario con calibración Platt estrictamente causal
   (entrenamiento base + embargo de ``h`` obs. + calibración logística en el tramo final de
   la ventana ya madura).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_PROB_EPS = 1e-4


def _clip_prob(probs: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)


def _logit(probs: np.ndarray) -> np.ndarray:
    clipped = _clip_prob(probs)
    return np.log(clipped / (1.0 - clipped))


@dataclass(frozen=True)
class ShockClassifierConfig:
    """Hiperparámetros conservadores del clasificador binario de shocks."""

    n_estimators: int = 80
    learning_rate: float = 0.05
    num_leaves: int = 8
    max_depth: int = 3
    min_child_samples: int = 25
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_lambda: float = 5.0
    calibration_fraction: float = 0.25
    random_state: int = 42


class EmpiricalShockRateBaseline:
    """Benchmark de alertas: frecuencia empírica móvil de shocks ya madurados."""

    model_id: str = "empirical_shock_rate"
    model_version: str = "1.0.0"
    display_name: str = "Tasa histórica móvil (benchmark 252 obs.)"

    def __init__(self, *, rolling_window_obs: int = 252) -> None:
        self.rolling_window_obs = rolling_window_obs
        self.rate_: float = 0.2

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> EmpiricalShockRateBaseline:
        del x_train
        y_arr = np.asarray(y_train, dtype=float)
        valid = y_arr[np.isfinite(y_arr)]
        if valid.size == 0:
            self.rate_ = 0.2
            return self
        tail = valid[-self.rolling_window_obs :] if self.rolling_window_obs > 0 else valid
        self.rate_ = float(np.clip(np.mean(tail), _PROB_EPS, 1.0 - _PROB_EPS))
        return self

    def predict_proba(self, x_pred: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x_pred, dtype=float)
        n = 1 if x_arr.ndim == 1 else x_arr.shape[0]
        return np.full(n, self.rate_, dtype=float)


class LogisticShockClassifier:
    """Clasificador logístico regularizado (referencia lineal transparente)."""

    model_id: str = "logistic_shock_calibrated"
    model_version: str = "1.0.0"
    display_name: str = "Regresión logística regularizada"

    def __init__(self, *, c_reg: float = 0.5, random_state: int = 42) -> None:
        self.c_reg = c_reg
        self.random_state = random_state
        self.scaler_: StandardScaler | None = None
        self.clf_: LogisticRegression | None = None
        self.fallback_rate_: float = 0.2

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> LogisticShockClassifier:
        x_arr = np.asarray(x_train, dtype=float)
        y_arr = np.asarray(y_train, dtype=int)
        self.fallback_rate_ = float(np.clip(np.mean(y_arr), _PROB_EPS, 1.0 - _PROB_EPS))
        if np.unique(y_arr).size < 2 or x_arr.shape[0] < 20:
            self.scaler_ = None
            self.clf_ = None
            return self

        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_arr)
        clf = LogisticRegression(
            C=self.c_reg,
            max_iter=500,
            random_state=self.random_state,
        )
        clf.fit(x_scaled, y_arr)
        self.scaler_ = scaler
        self.clf_ = clf
        return self

    def predict_proba(self, x_pred: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x_pred, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if self.clf_ is None or self.scaler_ is None:
            return np.full(x_arr.shape[0], self.fallback_rate_, dtype=float)
        probs = self.clf_.predict_proba(self.scaler_.transform(x_arr))[:, 1]
        return _clip_prob(probs)


class LightGBMShockClassifier:
    """LightGBM binario con calibración temporal Platt (con embargo interno)."""

    model_id: str = "lgbm_shock_calibrated"
    model_version: str = "1.0.0"
    display_name: str = "LightGBM clasificador de shocks (calibrado)"

    def __init__(
        self,
        *,
        horizon_obs: int = 5,
        config: ShockClassifierConfig | None = None,
    ) -> None:
        self.horizon_obs = horizon_obs
        self.config = config or ShockClassifierConfig()
        self.base_model_: lgb.LGBMClassifier | None = None
        self.calibrator_: LogisticRegression | None = None
        self.fallback_rate_: float = 0.2

    def _build_base(self, n_samples: int) -> lgb.LGBMClassifier:
        cfg = self.config
        effective_min_child = min(cfg.min_child_samples, max(5, n_samples // 6))
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            num_leaves=cfg.num_leaves,
            max_depth=cfg.max_depth,
            min_child_samples=effective_min_child,
            subsample=cfg.subsample,
            subsample_freq=cfg.subsample_freq,
            colsample_bytree=cfg.colsample_bytree,
            reg_lambda=cfg.reg_lambda,
            random_state=cfg.random_state,
            n_jobs=1,
            verbose=-1,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> LightGBMShockClassifier:
        x_arr = np.asarray(x_train, dtype=float)
        y_arr = np.asarray(y_train, dtype=int)
        n_total = x_arr.shape[0]
        self.fallback_rate_ = float(np.clip(np.mean(y_arr), _PROB_EPS, 1.0 - _PROB_EPS))
        self.base_model_ = None
        self.calibrator_ = None

        if np.unique(y_arr).size < 2 or n_total < 40:
            return self

        # División cronológica interna con embargo de `horizon_obs` para calibración Platt.
        cal_size = max(30, int(round(n_total * self.config.calibration_fraction)))
        base_end = n_total - cal_size - self.horizon_obs

        if base_end >= 60:
            x_base, y_base = x_arr[:base_end], y_arr[:base_end]
            x_cal, y_cal = (
                x_arr[base_end + self.horizon_obs :],
                y_arr[base_end + self.horizon_obs :],
            )
            if np.unique(y_base).size == 2 and np.unique(y_cal).size == 2 and y_cal.size >= 25:
                base = self._build_base(x_base.shape[0])
                base.fit(x_base, y_base)
                raw_cal = base.predict_proba(x_cal)[:, 1]
                cal_logits = _logit(raw_cal).reshape(-1, 1)
                calibrator = LogisticRegression(
                    C=1.0, max_iter=200, random_state=self.config.random_state
                )
                calibrator.fit(cal_logits, y_cal)
                self.base_model_ = base
                self.calibrator_ = calibrator
                return self

        # Si la ventana aún es pequeña, ajusta el clasificador base sin calibración separada.
        base = self._build_base(n_total)
        base.fit(x_arr, y_arr)
        self.base_model_ = base
        self.calibrator_ = None
        return self

    def predict_proba(self, x_pred: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x_pred, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if self.base_model_ is None:
            return np.full(x_arr.shape[0], self.fallback_rate_, dtype=float)
        raw = self.base_model_.predict_proba(x_arr)[:, 1]
        if self.calibrator_ is None:
            return _clip_prob(raw)
        calibrated = self.calibrator_.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
        return _clip_prob(calibrated)


def select_alert_threshold_on_dev(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    grid: np.ndarray | None = None,
) -> float:
    """Selecciona un umbral de alerta fijo en desarrollo maximizando F1 (con respaldo estable)."""
    actual = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    valid = np.isfinite(probs)
    actual = actual[valid]
    probs = probs[valid]
    if actual.size == 0 or np.unique(actual).size < 2:
        return 0.30

    candidates = grid if grid is not None else np.round(np.linspace(0.15, 0.70, 23), 4)
    best_threshold = float(np.clip(np.mean(actual), 0.15, 0.60))
    best_f1 = -1.0

    for th in candidates:
        preds = probs >= float(th)
        tp = int(np.sum(preds & (actual == 1)))
        fp = int(np.sum(preds & (actual == 0)))
        fn = int(np.sum((~preds) & (actual == 1)))
        if tp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = (2.0 * precision * recall) / (precision + recall)
        if math.isfinite(f1) and f1 > best_f1:
            best_f1 = f1
            best_threshold = float(th)

    return round(best_threshold, 4)
