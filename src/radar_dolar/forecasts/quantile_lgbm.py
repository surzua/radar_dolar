"""Modelo LightGBM por cuantiles (0,10 / 0,50 / 0,90) con corrección de cruces.

Documentación de corrección de cuantiles cruzados:
Cuando tres regresores cuantílicos entrenados por separado producen una inversión
(``q10 > q50`` o ``q50 > q90``), se registra explícitamente el evento
(``crossing_detected=True``) y se aplica reordenamiento monótono
(*quantile rearrangement*, Chernozhukov, Fernández-Val y Galichon, 2010), que
garantiza ``q10 <= q50 <= q90`` sin incrementar la pérdida pinball esperada.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from radar_dolar.forecasts.benchmarks import enforce_monotonic_quantiles
from radar_dolar.forecasts.volatility import ProbabilisticForecast

QUANTILE_LEVELS: tuple[float, float, float] = (0.10, 0.50, 0.90)


@dataclass(frozen=True)
class LightGBMQuantileConfig:
    """Hiperparámetros conservadores y deterministas fijados ex ante."""

    n_estimators: int = 100
    learning_rate: float = 0.05
    num_leaves: int = 8
    max_depth: int = 3
    min_child_samples: int = 30
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_lambda: float = 5.0
    random_state: int = 42


def detect_and_correct_quantile_crossing(
    q10: float,
    q50: float,
    q90: float,
) -> tuple[float, float, float, bool]:
    """Detecta cuantiles cruzados y aplica reordenamiento monótono documentado."""
    raw = (float(q10), float(q50), float(q90))
    crossed = (raw[0] > raw[1]) or (raw[1] > raw[2])
    nq10, nq50, nq90 = enforce_monotonic_quantiles(*raw)
    return nq10, nq50, nq90, crossed


class LightGBMQuantileModel:
    """Regresión cuantílica LightGBM para retornos logarítmicos USD/CLP."""

    model_id: str = "lgbm_quantile"
    model_version: str = "1.0.0"
    display_name: str = "LightGBM cuantílico (0,10 / 0,50 / 0,90)"

    def __init__(self, config: LightGBMQuantileConfig | None = None) -> None:
        self.config = config or LightGBMQuantileConfig()
        self.models_: dict[float, lgb.LGBMRegressor] = {}
        self.feature_names_: tuple[str, ...] = ()

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        feature_names: tuple[str, ...] | None = None,
    ) -> LightGBMQuantileModel:
        """Entrena tres regresores cuantílicos independientes sobre pares ya maduros."""
        x_arr = np.asarray(x_train, dtype=float)
        y_arr = np.asarray(y_train, dtype=float)
        if x_arr.ndim != 2 or x_arr.shape[0] != y_arr.shape[0]:
            msg = "x_train debe ser 2D y coincidir en filas con y_train."
            raise ValueError(msg)
        if x_arr.shape[0] < 30:
            msg = (
                f"Se requieren al menos 30 filas maduras para LightGBM, recibidas: {x_arr.shape[0]}"
            )
            raise ValueError(msg)

        cfg = self.config
        effective_min_child = min(cfg.min_child_samples, max(5, x_arr.shape[0] // 5))
        fitted: dict[float, lgb.LGBMRegressor] = {}

        for q in QUANTILE_LEVELS:
            reg = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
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
            reg.fit(x_arr, y_arr)
            fitted[q] = reg

        self.models_ = fitted
        self.feature_names_ = (
            tuple(feature_names)
            if feature_names is not None
            else tuple(f"f_{idx}" for idx in range(x_arr.shape[1]))
        )
        return self

    def predict_batch(
        self,
        x_pred: np.ndarray,
        reference_prices_clp: np.ndarray,
    ) -> list[ProbabilisticForecast]:
        """Emite pronósticos cuantílicos corregidos para un lote de cortes."""
        if not self.models_:
            msg = "Debe llamar a fit() antes de predecir con LightGBMQuantileModel."
            raise RuntimeError(msg)

        x_arr = np.asarray(x_pred, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        prices = np.asarray(reference_prices_clp, dtype=float)
        if prices.shape[0] != x_arr.shape[0]:
            msg = "reference_prices_clp debe coincidir con el número de filas de x_pred."
            raise ValueError(msg)

        raw_q10 = np.asarray(self.models_[0.10].predict(x_arr), dtype=float)
        raw_q50 = np.asarray(self.models_[0.50].predict(x_arr), dtype=float)
        raw_q90 = np.asarray(self.models_[0.90].predict(x_arr), dtype=float)

        forecasts: list[ProbabilisticForecast] = []
        for idx in range(x_arr.shape[0]):
            ref_price = float(prices[idx])
            if not math.isfinite(ref_price) or ref_price <= 0:
                msg = f"reference_price_clp inválido en índice {idx}: {ref_price}"
                raise ValueError(msg)

            nq10, nq50, nq90, crossed = detect_and_correct_quantile_crossing(
                raw_q10[idx], raw_q50[idx], raw_q90[idx]
            )
            forecasts.append(
                ProbabilisticForecast(
                    model_id=self.model_id,
                    model_version=self.model_version,
                    pred_return_q10=nq10,
                    pred_return_q50=nq50,
                    pred_return_q90=nq90,
                    pred_price_q10=ref_price * math.exp(nq10),
                    pred_price_q50=ref_price * math.exp(nq50),
                    pred_price_q90=ref_price * math.exp(nq90),
                    crossing_detected=crossed,
                    dist_family=None,
                )
            )
        return forecasts

    def feature_importances_normalized(self) -> dict[str, float]:
        """Importancia descriptiva (ganancia normalizada) promedio en los 3 cuantiles.

        Nota metodológica: las importancias son estrictamente descriptivas y
        **no** representan efectos causales.
        """
        if not self.models_ or not self.feature_names_:
            return {}

        n_features = len(self.feature_names_)
        accum = np.zeros(n_features, dtype=float)
        for reg in self.models_.values():
            gains = np.asarray(reg.booster_.feature_importance(importance_type="gain"), dtype=float)
            total = float(np.sum(gains))
            if total > 0.0:
                accum += gains / total
        accum /= float(len(self.models_))
        total_accum = float(np.sum(accum))
        if total_accum > 0.0:
            accum /= total_accum
        return {name: float(val) for name, val in zip(self.feature_names_, accum, strict=True)}
