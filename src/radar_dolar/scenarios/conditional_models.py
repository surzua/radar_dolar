"""Modelos cuantílicos condicionales con serialización segura sin ``pickle`` (Etapa 6).

Implementa dos modelos condicionales sobre ``(X_t, r_Cu[t,h], r_USDG[t,h])``:
1. ``LinearQuantileConditionalModel``: regresión cuantílica lineal L1 (solver HiGHS)
   con estandarización ajustada estrictamente sobre entrenamiento y serialización JSON.
2. ``LightGBMConditionalModel``: regresión cuantílica LightGBM serializada mediante
   ``booster.model_to_string()`` (UTF-8 auditable, sin ``pickle``).

Ambos detectan y corrigen cruces cuantílicos mediante reordenamiento monótono
(Chernozhukov, Fernández-Val y Galichon, 2010).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

from radar_dolar.features.conditional import (
    LGBM_CONDITIONAL_FEATURE_COLUMNS,
    LINEAR_CONDITIONAL_FEATURE_COLUMNS,
    build_single_scenario_feature_vector,
    pct_change_to_log_return,
)
from radar_dolar.forecasts.quantile_lgbm import (
    QUANTILE_LEVELS,
    LightGBMQuantileConfig,
    detect_and_correct_quantile_crossing,
)
from radar_dolar.forecasts.volatility import ProbabilisticForecast
from radar_dolar.scenarios.support import ScenarioSupportEvaluator


@dataclass(frozen=True)
class LinearQuantileConfig:
    """Hiperparámetro de regularización L1 congelado para regresión cuantílica lineal."""

    alpha: float = 0.0005

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LinearQuantileConditionalModel:
    """Modelo condicional lineal por cuantiles (0,10 / 0,50 / 0,90) serializable en JSON."""

    model_id: str = "conditional_linear_qr"
    model_version: str = "1.0.0"
    display_name: str = "Regresión cuantílica lineal condicional (L1)"

    def __init__(self, config: LinearQuantileConfig | None = None) -> None:
        self.config = config or LinearQuantileConfig()
        self.feature_names_: tuple[str, ...] = ()
        self.scaler_mean_: np.ndarray | None = None
        self.scaler_scale_: np.ndarray | None = None
        self.intercepts_: dict[float, float] = {}
        self.coefs_: dict[float, np.ndarray] = {}

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        feature_names: tuple[str, ...] | None = None,
    ) -> LinearQuantileConditionalModel:
        """Ajusta estandarizador y 3 regresores cuantílicos lineales solo en entrenamiento."""
        x_arr = np.asarray(x_train, dtype=float)
        y_arr = np.asarray(y_train, dtype=float)
        if x_arr.ndim != 2 or x_arr.shape[0] != y_arr.shape[0]:
            msg = "x_train debe ser 2D y coincidir en filas con y_train."
            raise ValueError(msg)
        if x_arr.shape[0] < 25:
            msg = f"Se requieren al menos 25 filas maduras, recibidas: {x_arr.shape[0]}"
            raise ValueError(msg)

        mean = np.mean(x_arr, axis=0)
        std = np.std(x_arr, axis=0, ddof=0)
        scale = np.where(std > 1e-8, std, 1.0)
        x_scaled = (x_arr - mean) / scale

        intercepts: dict[float, float] = {}
        coefs: dict[float, np.ndarray] = {}
        for q in QUANTILE_LEVELS:
            reg = QuantileRegressor(
                quantile=q,
                alpha=self.config.alpha,
                solver="highs-ipm",
            )
            reg.fit(x_scaled, y_arr)
            intercepts[q] = float(reg.intercept_)
            coefs[q] = np.asarray(reg.coef_, dtype=float)

        self.scaler_mean_ = mean
        self.scaler_scale_ = scale
        self.intercepts_ = intercepts
        self.coefs_ = coefs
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
        """Emite cuantiles condicionales con corrección monótona ante cruces."""
        if self.scaler_mean_ is None or self.scaler_scale_ is None or not self.coefs_:
            msg = "Debe llamar a fit() o from_dict() antes de predecir."
            raise RuntimeError(msg)

        x_arr = np.asarray(x_pred, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        prices = np.asarray(reference_prices_clp, dtype=float)
        if prices.shape[0] != x_arr.shape[0]:
            msg = "reference_prices_clp debe coincidir en longitud con x_pred."
            raise ValueError(msg)

        x_scaled = (x_arr - self.scaler_mean_) / self.scaler_scale_
        raw_q10 = self.intercepts_[0.10] + x_scaled @ self.coefs_[0.10]
        raw_q50 = self.intercepts_[0.50] + x_scaled @ self.coefs_[0.50]
        raw_q90 = self.intercepts_[0.90] + x_scaled @ self.coefs_[0.90]

        out: list[ProbabilisticForecast] = []
        for idx in range(x_arr.shape[0]):
            ref_price = float(prices[idx])
            if not math.isfinite(ref_price) or ref_price <= 0:
                msg = f"reference_price_clp inválido: {ref_price}"
                raise ValueError(msg)
            nq10, nq50, nq90, crossed = detect_and_correct_quantile_crossing(
                raw_q10[idx], raw_q50[idx], raw_q90[idx]
            )
            out.append(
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
        return out

    def median_sensitivities_original_scale(self) -> dict[str, float]:
        """Retorna pendientes marginales descriptivas del cuantil q50 en escala original."""
        if self.scaler_scale_ is None or 0.50 not in self.coefs_:
            return {}
        raw_coef = self.coefs_[0.50] / self.scaler_scale_
        return {
            name: float(val) for name, val in zip(self.feature_names_, raw_coef, strict=True)
        }

    def to_dict(self) -> dict[str, Any]:
        """Serializa el modelo ajustado a JSON puro (cero pickle)."""
        if self.scaler_mean_ is None or self.scaler_scale_ is None or not self.coefs_:
            msg = "No se puede serializar un modelo lineal no ajustado."
            raise RuntimeError(msg)
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "display_name": self.display_name,
            "config": self.config.to_dict(),
            "feature_names": list(self.feature_names_),
            "scaler_mean": [float(v) for v in self.scaler_mean_],
            "scaler_scale": [float(v) for v in self.scaler_scale_],
            "intercepts": {f"{q:.2f}": float(v) for q, v in self.intercepts_.items()},
            "coefs": {
                f"{q:.2f}": [float(c) for c in arr] for q, arr in self.coefs_.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LinearQuantileConditionalModel:
        """Reconstruye el modelo lineal cuantílico desde JSON."""
        cfg_raw = payload.get("config", {})
        model = cls(config=LinearQuantileConfig(alpha=float(cfg_raw.get("alpha", 0.0005))))
        model.feature_names_ = tuple(str(name) for name in payload["feature_names"])
        model.scaler_mean_ = np.asarray(payload["scaler_mean"], dtype=float)
        model.scaler_scale_ = np.asarray(payload["scaler_scale"], dtype=float)
        model.intercepts_ = {
            float(k): float(v) for k, v in payload["intercepts"].items()
        }
        model.coefs_ = {
            float(k): np.asarray(v, dtype=float) for k, v in payload["coefs"].items()
        }
        return model


class LightGBMConditionalModel:
    """LightGBM cuantílico condicional serializable mediante ``model_to_string()``."""

    model_id: str = "conditional_lgbm_qr"
    model_version: str = "1.0.0"
    display_name: str = "LightGBM cuantílico condicional (0,10 / 0,50 / 0,90)"

    def __init__(self, config: LightGBMQuantileConfig | None = None) -> None:
        self.config = config or LightGBMQuantileConfig()
        self.boosters_: dict[float, lgb.Booster] = {}
        self.feature_names_: tuple[str, ...] = ()

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        feature_names: tuple[str, ...] | None = None,
    ) -> LightGBMConditionalModel:
        """Entrena tres boosters LightGBM cuantílicos sobre pares maduros."""
        x_arr = np.asarray(x_train, dtype=float)
        y_arr = np.asarray(y_train, dtype=float)
        if x_arr.ndim != 2 or x_arr.shape[0] != y_arr.shape[0]:
            msg = "x_train debe ser 2D y coincidir en filas con y_train."
            raise ValueError(msg)
        if x_arr.shape[0] < 30:
            msg = f"Se requieren al menos 30 filas maduras para LightGBM, recibidas: {x_arr.shape[0]}"
            raise ValueError(msg)

        cfg = self.config
        effective_min_child = min(cfg.min_child_samples, max(5, x_arr.shape[0] // 5))
        boosters: dict[float, lgb.Booster] = {}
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
            boosters[q] = reg.booster_

        self.boosters_ = boosters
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
        """Emite predicciones cuantílicas condicionales con reordenamiento monótono."""
        if not self.boosters_:
            msg = "Debe llamar a fit() o from_dict() antes de predecir."
            raise RuntimeError(msg)

        x_arr = np.asarray(x_pred, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        prices = np.asarray(reference_prices_clp, dtype=float)
        if prices.shape[0] != x_arr.shape[0]:
            msg = "reference_prices_clp debe coincidir en longitud con x_pred."
            raise ValueError(msg)

        raw_q10 = np.asarray(self.boosters_[0.10].predict(x_arr), dtype=float)
        raw_q50 = np.asarray(self.boosters_[0.50].predict(x_arr), dtype=float)
        raw_q90 = np.asarray(self.boosters_[0.90].predict(x_arr), dtype=float)

        out: list[ProbabilisticForecast] = []
        for idx in range(x_arr.shape[0]):
            ref_price = float(prices[idx])
            if not math.isfinite(ref_price) or ref_price <= 0:
                msg = f"reference_price_clp inválido: {ref_price}"
                raise ValueError(msg)
            nq10, nq50, nq90, crossed = detect_and_correct_quantile_crossing(
                raw_q10[idx], raw_q50[idx], raw_q90[idx]
            )
            out.append(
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
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serializa los 3 boosters LightGBM en texto UTF-8 sin ``pickle``."""
        if not self.boosters_:
            msg = "No se puede serializar un modelo LightGBM no ajustado."
            raise RuntimeError(msg)
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "display_name": self.display_name,
            "config": asdict(self.config),
            "feature_names": list(self.feature_names_),
            "booster_strings": {
                f"{q:.2f}": booster.model_to_string() for q, booster in self.boosters_.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LightGBMConditionalModel:
        """Reconstruye los boosters desde cadenas UTF-8 de LightGBM."""
        cfg_raw = payload.get("config", {})
        cfg = LightGBMQuantileConfig(
            n_estimators=int(cfg_raw.get("n_estimators", 100)),
            learning_rate=float(cfg_raw.get("learning_rate", 0.05)),
            num_leaves=int(cfg_raw.get("num_leaves", 8)),
            max_depth=int(cfg_raw.get("max_depth", 3)),
            min_child_samples=int(cfg_raw.get("min_child_samples", 30)),
            subsample=float(cfg_raw.get("subsample", 0.8)),
            subsample_freq=int(cfg_raw.get("subsample_freq", 1)),
            colsample_bytree=float(cfg_raw.get("colsample_bytree", 0.8)),
            reg_lambda=float(cfg_raw.get("reg_lambda", 5.0)),
            random_state=int(cfg_raw.get("random_state", 42)),
        )
        model = cls(config=cfg)
        model.feature_names_ = tuple(str(name) for name in payload["feature_names"])
        model.boosters_ = {
            float(k): lgb.Booster(model_str=str(v))
            for k, v in payload["booster_strings"].items()
        }
        return model


ConditionalModelType = LinearQuantileConditionalModel | LightGBMConditionalModel


def predict_single_conditional_scenario(
    model: ConditionalModelType,
    *,
    latest_state: dict[str, float],
    reference_price_clp: float,
    copper_pct: float,
    global_usd_pct: float,
) -> ProbabilisticForecast:
    """Evalúa un escenario individual ``(Δ% Cobre, Δ% USD Global)`` en tiempo real (< 5 ms)."""
    feature_cols = (
        model.feature_names_
        if model.feature_names_
        else (
            LINEAR_CONDITIONAL_FEATURE_COLUMNS
            if isinstance(model, LinearQuantileConditionalModel)
            else LGBM_CONDITIONAL_FEATURE_COLUMNS
        )
    )
    x_vec = build_single_scenario_feature_vector(
        latest_state,
        copper_return=pct_change_to_log_return(copper_pct),
        global_usd_return=pct_change_to_log_return(global_usd_pct),
        feature_columns=feature_cols,
    )
    return model.predict_batch(x_vec, np.asarray([reference_price_clp], dtype=float))[0]


def build_response_surface_grid(
    models_by_id: dict[str, ConditionalModelType],
    *,
    support_evaluator: ScenarioSupportEvaluator,
    latest_state: dict[str, float],
    reference_price_clp: float,
    horizon_obs: int,
    grid_points_per_axis: int = 25,
    marginal_quantile_low: float = 0.005,
    marginal_quantile_high: float = 0.995,
) -> pd.DataFrame:
    """Precalcula grilla 2D de respuesta condicional con máscara explícita fuera de soporte."""
    ep_df = support_evaluator.episodes_df
    cu_pct_hist = np.expm1(ep_df["scenario_copper_return"].to_numpy(dtype=float)) * 100.0
    usdg_pct_hist = np.expm1(ep_df["scenario_global_usd_return"].to_numpy(dtype=float)) * 100.0

    cu_grid = np.linspace(
        float(np.quantile(cu_pct_hist, marginal_quantile_low)),
        float(np.quantile(cu_pct_hist, marginal_quantile_high)),
        max(5, int(grid_points_per_axis)),
    )
    usdg_grid = np.linspace(
        float(np.quantile(usdg_pct_hist, marginal_quantile_low)),
        float(np.quantile(usdg_pct_hist, marginal_quantile_high)),
        max(5, int(grid_points_per_axis)),
    )

    # Pre-evaluar soporte en cada nodo de la grilla (independiente del modelo)
    grid_nodes: list[dict[str, Any]] = []
    for cu_val in cu_grid:
        for usdg_val in usdg_grid:
            sup = support_evaluator.evaluate(float(cu_val), float(usdg_val))
            grid_nodes.append(
                {
                    "copper_pct": float(cu_val),
                    "global_usd_pct": float(usdg_val),
                    "support_status": sup.status,
                    "is_blocked": sup.is_blocked,
                    "n_comparable_obs": sup.n_comparable_obs,
                }
            )

    rows: list[dict[str, Any]] = []
    supported_indices = [idx for idx, node in enumerate(grid_nodes) if not node["is_blocked"]]
    for model_id, model in models_by_id.items():
        fc_by_node: dict[int, ProbabilisticForecast] = {}
        if supported_indices:
            feature_cols = (
                model.feature_names_
                if model.feature_names_
                else (
                    LINEAR_CONDITIONAL_FEATURE_COLUMNS
                    if isinstance(model, LinearQuantileConditionalModel)
                    else LGBM_CONDITIONAL_FEATURE_COLUMNS
                )
            )
            x_batch = np.vstack(
                [
                    build_single_scenario_feature_vector(
                        latest_state,
                        copper_return=pct_change_to_log_return(grid_nodes[idx]["copper_pct"]),
                        global_usd_return=pct_change_to_log_return(
                            grid_nodes[idx]["global_usd_pct"]
                        ),
                        feature_columns=feature_cols,
                    )
                    for idx in supported_indices
                ]
            )
            ref_arr = np.full(len(supported_indices), float(reference_price_clp), dtype=float)
            preds = model.predict_batch(x_batch, ref_arr)
            fc_by_node = dict(zip(supported_indices, preds, strict=True))

        for idx, node in enumerate(grid_nodes):
            if node["is_blocked"]:
                rows.append(
                    {
                        "horizon_obs": int(horizon_obs),
                        "model_id": model_id,
                        "copper_pct": node["copper_pct"],
                        "global_usd_pct": node["global_usd_pct"],
                        "support_status": node["support_status"],
                        "is_blocked": True,
                        "n_comparable_obs": node["n_comparable_obs"],
                        "pred_return_q10": float("nan"),
                        "pred_return_q50": float("nan"),
                        "pred_return_q90": float("nan"),
                        "pred_price_q10": float("nan"),
                        "pred_price_q50": float("nan"),
                        "pred_price_q90": float("nan"),
                    }
                )
            else:
                fc = fc_by_node[idx]
                rows.append(
                    {
                        "horizon_obs": int(horizon_obs),
                        "model_id": model_id,
                        "copper_pct": node["copper_pct"],
                        "global_usd_pct": node["global_usd_pct"],
                        "support_status": node["support_status"],
                        "is_blocked": False,
                        "n_comparable_obs": node["n_comparable_obs"],
                        "pred_return_q10": fc.pred_return_q10,
                        "pred_return_q50": fc.pred_return_q50,
                        "pred_return_q90": fc.pred_return_q90,
                        "pred_price_q10": fc.pred_price_q10,
                        "pred_price_q50": fc.pred_price_q50,
                        "pred_price_q90": fc.pred_price_q90,
                    }
                )
    return pd.DataFrame(rows)
