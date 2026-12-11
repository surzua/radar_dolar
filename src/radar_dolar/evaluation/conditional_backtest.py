"""Backtest walk-forward del Laboratorio de escenarios condicionales (Etapa 6).

Separa explícitamente dos regímenes en los mismos cortes cronológicos y embargo ``h``
que las Etapas 2, 3 y 5 (``development <= 2024-12-31``, ``holdout 2025+``, cero tuning
en holdout):

1. **Pronóstico operativo ex ante** (solo información conocida en el corte ``t``):
   - ``unconditional_rw``: Nivel sin cambio + bandas empíricas móviles (benchmark).
   - ``exogenous_lagged_lgbm``: LightGBM cuantílico con variables endógenas + rezagos
     de cobre y dólar global conocidos en ``t``.
2. **Evaluación condicional retrospectiva** (escenario futuro observado ex post en
   ``[t, t+h]`` — *oráculo retrospectivo, nunca presentado como pronóstico operativo*):
   - ``conditional_linear_qr``: Regresión cuantílica lineal L1 condicional (benchmark lineal).
   - ``conditional_lgbm_qr``: LightGBM cuantílico condicional.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from radar_dolar.config import BCCH_USD_OBSERVADO_SERIES_ID, DEFAULT_HORIZONS_OBS
from radar_dolar.evaluation.ablation import (
    _classify_ablation_verdict,
    _row_mean_pinball,
    moving_block_bootstrap_diff_ci,
)
from radar_dolar.evaluation.metrics import compute_metrics_frame
from radar_dolar.evaluation.probabilistic_backtest import _assign_split, _build_refit_schedule
from radar_dolar.features.conditional import (
    ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS,
    LGBM_CONDITIONAL_FEATURE_COLUMNS,
    LINEAR_CONDITIONAL_FEATURE_COLUMNS,
    MIN_CONDITIONAL_HISTORY_OBS,
    build_causal_exogenous_feature_matrix,
    build_conditional_horizon_dataset,
)
from radar_dolar.forecasts import (
    LightGBMQuantileConfig,
    LightGBMQuantileModel,
    NaiveZeroReturnBenchmark,
)
from radar_dolar.ingestion.exogenous import (
    BCCH_COPPER_SERIES_ID,
    DEFAULT_GLOBAL_USD_WEIGHTS,
    GLOBAL_USD_INDEX_ID,
)
from radar_dolar.scenarios.conditional_models import (
    ConditionalModelType,
    LightGBMConditionalModel,
    LinearQuantileConditionalModel,
    LinearQuantileConfig,
    build_response_surface_grid,
)
from radar_dolar.scenarios.support import ScenarioSupportEvaluator, SupportConfig

DEFAULT_SCENARIOS_CONFIG_PATH = Path("configs/scenarios_v1.toml")

CONDITIONAL_RETROSPECTIVE_NOTE = (
    "Evaluación condicional retrospectiva (escenario ex post): mide qué tan bien calibrada "
    "está la distribución condicional del USD/CLP cuando se conocen las variaciones efectivas "
    "de cobre y dólar global en [t, t+h]. No constituye un pronóstico operativo ex ante."
)


@dataclass(frozen=True)
class ScenariosConfig:
    """Configuración congelada de Etapa 6 (Laboratorio de escenarios)."""

    scenarios_id: str = "scenarios_v1"
    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID
    copper_series_id: str = BCCH_COPPER_SERIES_ID
    global_usd_index_id: str = GLOBAL_USD_INDEX_ID
    horizons_obs: tuple[int, ...] = DEFAULT_HORIZONS_OBS
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    rolling_window_obs: int = 252
    min_warmup_obs: int = 252
    refit_step_obs: int = 21
    development_end_date: date = date(2024, 12, 31)
    bootstrap_replicates: int = 400
    bootstrap_seed: int = 42
    global_usd_weights: tuple[tuple[str, float], ...] = tuple(DEFAULT_GLOBAL_USD_WEIGHTS.items())
    support_config: SupportConfig = SupportConfig()
    grid_points_per_axis: int = 25
    marginal_quantile_low: float = 0.005
    marginal_quantile_high: float = 0.995
    linear_config: LinearQuantileConfig = LinearQuantileConfig()
    lgbm_config: LightGBMQuantileConfig = LightGBMQuantileConfig()

    @property
    def global_usd_weights_dict(self) -> dict[str, float]:
        return dict(self.global_usd_weights)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["development_end_date"] = self.development_end_date.isoformat()
        payload["horizons_obs"] = list(self.horizons_obs)
        payload["quantiles"] = list(self.quantiles)
        payload["global_usd_weights"] = dict(self.global_usd_weights)
        return payload


@dataclass(frozen=True)
class ConditionalBacktestResult:
    """Resultado completo del backtest condicional y artefactos interactivos de Etapa 6."""

    config: ScenariosConfig
    data_version: str
    predictions_df: pd.DataFrame
    metrics_overall_df: pd.DataFrame
    metrics_by_year_df: pd.DataFrame
    model_comparison_df: pd.DataFrame
    historical_episodes_df: pd.DataFrame
    unconditional_latest_df: pd.DataFrame
    response_surface_grid_df: pd.DataFrame
    fitted_models_payload: dict[str, Any]
    latest_state: dict[str, Any]
    embargo_counts: dict[int, int]
    crossing_summary: dict[str, Any]


def load_scenarios_config(path: Path = DEFAULT_SCENARIOS_CONFIG_PATH) -> ScenariosConfig:
    """Carga configuración congelada de Etapa 6 desde TOML."""
    if not path.exists():
        return ScenariosConfig()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    raw_weights = data.get("global_usd_weights", DEFAULT_GLOBAL_USD_WEIGHTS)
    weights_tuple = tuple((str(k).upper(), float(v)) for k, v in raw_weights.items())

    sup_raw = data.get("support", {})
    sup_cfg = SupportConfig(
        neighbor_radius_std=float(sup_raw.get("neighbor_radius_std", 0.75)),
        min_neighbors_allowed=int(sup_raw.get("min_neighbors_allowed", 5)),
        high_support_neighbors=int(sup_raw.get("high_support_neighbors", 25)),
        high_support_mahalanobis_quantile=float(
            sup_raw.get("high_support_mahalanobis_quantile", 0.95)
        ),
        max_mahalanobis_quantile=float(sup_raw.get("max_mahalanobis_quantile", 0.995)),
        max_comparable_examples=int(sup_raw.get("max_comparable_examples", 15)),
    )

    grid_raw = data.get("response_grid", {})
    lin_raw = data.get("linear_quantile", {})
    lgb_raw = data.get("lgbm_conditional", {})
    lgb_cfg = LightGBMQuantileConfig(
        n_estimators=int(lgb_raw.get("n_estimators", 100)),
        learning_rate=float(lgb_raw.get("learning_rate", 0.05)),
        num_leaves=int(lgb_raw.get("num_leaves", 8)),
        max_depth=int(lgb_raw.get("max_depth", 3)),
        min_child_samples=int(lgb_raw.get("min_child_samples", 30)),
        subsample=float(lgb_raw.get("subsample", 0.8)),
        subsample_freq=int(lgb_raw.get("subsample_freq", 1)),
        colsample_bytree=float(lgb_raw.get("colsample_bytree", 0.8)),
        reg_lambda=float(lgb_raw.get("reg_lambda", 5.0)),
        random_state=int(lgb_raw.get("random_state", 42)),
    )

    return ScenariosConfig(
        scenarios_id=str(data.get("scenarios_id", "scenarios_v1")),
        series_id=str(data.get("series_id", BCCH_USD_OBSERVADO_SERIES_ID)),
        copper_series_id=str(data.get("copper_series_id", BCCH_COPPER_SERIES_ID)),
        global_usd_index_id=str(data.get("global_usd_index_id", GLOBAL_USD_INDEX_ID)),
        horizons_obs=tuple(int(h) for h in data.get("horizons_obs", DEFAULT_HORIZONS_OBS)),
        quantiles=tuple(float(q) for q in data.get("quantiles", (0.10, 0.50, 0.90))),
        rolling_window_obs=int(data.get("rolling_window_obs", 252)),
        min_warmup_obs=int(data.get("min_warmup_obs", 252)),
        refit_step_obs=int(data.get("refit_step_obs", 21)),
        development_end_date=date.fromisoformat(
            str(data.get("development_end_date", "2024-12-31"))
        ),
        bootstrap_replicates=int(data.get("bootstrap_replicates", 400)),
        bootstrap_seed=int(data.get("bootstrap_seed", 42)),
        global_usd_weights=weights_tuple,
        support_config=sup_cfg,
        grid_points_per_axis=int(grid_raw.get("grid_points_per_axis", 25)),
        marginal_quantile_low=float(grid_raw.get("marginal_quantile_low", 0.005)),
        marginal_quantile_high=float(grid_raw.get("marginal_quantile_high", 0.995)),
        linear_config=LinearQuantileConfig(alpha=float(lin_raw.get("alpha", 0.0005))),
        lgbm_config=lgb_cfg,
    )


def _compute_paired_comparisons(
    predictions_df: pd.DataFrame,
    *,
    config: ScenariosConfig,
) -> pd.DataFrame:
    """Compara brazos pareados por split y horizonte usando circular moving block bootstrap."""
    matured = predictions_df.loc[
        predictions_df["is_matured"] & (predictions_df["split"] != "embargo")
    ].copy()
    if matured.empty:
        return pd.DataFrame()

    pairs = [
        (
            "exog_lagged_vs_rw",
            "ex_ante_operational",
            "exogenous_lagged_lgbm",
            "unconditional_rw",
            "Exógenas rezagadas (ex ante) vs. Benchmark RW",
        ),
        (
            "cond_linear_vs_rw",
            "conditional_retrospective_oracle",
            "conditional_linear_qr",
            "unconditional_rw",
            "Condicional lineal (escenario ex post) vs. Benchmark RW",
        ),
        (
            "cond_lgbm_vs_rw",
            "conditional_retrospective_oracle",
            "conditional_lgbm_qr",
            "unconditional_rw",
            "Condicional LightGBM (escenario ex post) vs. Benchmark RW",
        ),
        (
            "cond_lgbm_vs_cond_linear",
            "conditional_retrospective_oracle",
            "conditional_lgbm_qr",
            "conditional_linear_qr",
            "Condicional LightGBM vs. Condicional lineal L1",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for (split, horizon_obs), grp in matured.groupby(["split", "horizon_obs"], sort=True):
        h_int = int(horizon_obs)
        by_model = {
            str(mid): sub.sort_values("cutoff_index").set_index("cutoff_index")
            for mid, sub in grp.groupby("model_id")
        }
        for comp_id, regime, cand_id, ref_id, label in pairs:
            if cand_id not in by_model or ref_id not in by_model:
                continue
            cand_df = by_model[cand_id]
            ref_df = by_model[ref_id]
            common_idx = cand_df.index.intersection(ref_df.index)
            if len(common_idx) == 0:
                continue
            c_sub = cand_df.loc[common_idx]
            r_sub = ref_df.loc[common_idx]

            loss_cand = _row_mean_pinball(c_sub)
            loss_ref = _row_mean_pinball(r_sub)
            delta, ci_lo, ci_hi = moving_block_bootstrap_diff_ci(
                loss_cand,
                loss_ref,
                block_size=max(h_int, 5),
                n_replicates=config.bootstrap_replicates,
                seed=config.bootstrap_seed + h_int,
            )
            mean_cand = float(np.mean(loss_cand))
            mean_ref = float(np.mean(loss_ref))
            gain_pct = ((mean_ref - mean_cand) / mean_ref) * 100.0 if mean_ref > 0 else 0.0

            width_cand = float(
                np.mean(c_sub["pred_price_q90"].to_numpy() - c_sub["pred_price_q10"].to_numpy())
            )
            width_ref = float(
                np.mean(r_sub["pred_price_q90"].to_numpy() - r_sub["pred_price_q10"].to_numpy())
            )
            width_reduction_pct = (
                ((width_ref - width_cand) / width_ref) * 100.0 if width_ref > 0 else 0.0
            )

            rows.append(
                {
                    "split": str(split),
                    "horizon_obs": h_int,
                    "comparison_id": comp_id,
                    "comparison_label": label,
                    "regime": regime,
                    "candidate_model_id": cand_id,
                    "reference_model_id": ref_id,
                    "n_obs": int(len(common_idx)),
                    "pinball_candidate": mean_cand,
                    "pinball_reference": mean_ref,
                    "delta_pinball": delta,
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "pinball_gain_pct": gain_pct,
                    "avg_width_candidate_clp": width_cand,
                    "avg_width_reference_clp": width_ref,
                    "width_reduction_pct": width_reduction_pct,
                    "verdict": _classify_ablation_verdict(delta, ci_lo, ci_hi),
                }
            )
    return pd.DataFrame(rows)


def run_conditional_scenario_backtest(
    panel_df: pd.DataFrame,
    *,
    config: ScenariosConfig | None = None,
    data_version: str | None = None,
) -> ConditionalBacktestResult:
    """Ejecuta backtest walk-forward condicional, ajusta modelos finales y construye grilla 2D."""
    cfg = config or ScenariosConfig()
    if panel_df.empty:
        msg = "El panel exógeno está vacío; no se puede ejecutar el laboratorio de escenarios."
        raise ValueError(msg)

    feat_df = build_causal_exogenous_feature_matrix(panel_df)
    n_obs = len(feat_df)
    min_needed = max(cfg.min_warmup_obs, MIN_CONDITIONAL_HISTORY_OBS) + max(cfg.horizons_obs) + 35
    if n_obs < min_needed:
        msg = (
            f"Se requieren al menos {min_needed} observaciones alineadas para ejecutar Etapa 6; "
            f"recibidas: {n_obs}."
        )
        raise ValueError(msg)

    obs_dates = feat_df["observation_date"].tolist()
    dev_end_idx = max(
        (i for i, d in enumerate(obs_dates) if d <= cfg.development_end_date), default=-1
    )
    prices = feat_df["usd_clp"].to_numpy(dtype=float)
    last_idx = n_obs - 1
    last_date = obs_dates[last_idx]
    resolved_version = data_version or str(
        panel_df["version"].iloc[-1] if "version" in panel_df.columns else "local_panel"
    )

    rw_model = NaiveZeroReturnBenchmark(rolling_window_obs=cfg.rolling_window_obs)

    prediction_records: list[dict[str, Any]] = []
    episodes_frames: list[pd.DataFrame] = []
    uncond_latest_records: list[dict[str, Any]] = []
    grid_frames: list[pd.DataFrame] = []
    fitted_models_by_h: dict[str, Any] = {}
    n_train_by_h: dict[str, int] = {}
    trained_through_by_h: dict[str, str] = {}
    embargo_counts: dict[int, int] = {}

    x_state_all = feat_df[list(ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS)].to_numpy(dtype=float)

    for h in cfg.horizons_obs:
        h_df = build_conditional_horizon_dataset(feat_df, horizon_obs=h)
        if h_df.empty:
            continue

        h_df["split"] = [
            _assign_split(
                cutoff_idx=int(c_idx),
                target_idx=int(t_idx),
                dev_end_idx=dev_end_idx,
            )
            for c_idx, t_idx in zip(h_df["cutoff_index"], h_df["target_index"], strict=True)
        ]

        # Guardar nube de episodios maduros (después del warmup de features para consistencia)
        valid_ep_mask = h_df["cutoff_index"].to_numpy(dtype=int) >= MIN_CONDITIONAL_HISTORY_OBS
        ep_cols = [
            "horizon_obs",
            "cutoff_date",
            "target_date",
            "split",
            "reference_price_clp",
            "actual_price_clp",
            "actual_return",
            "reference_copper_usd_lb",
            "actual_copper_usd_lb",
            "scenario_copper_return",
            "reference_global_usd_index",
            "actual_global_usd_index",
            "scenario_global_usd_return",
        ]
        ep_h = h_df.loc[valid_ep_mask, ep_cols].copy().reset_index(drop=True)
        episodes_frames.append(ep_h)

        # Preparar matrices para walk-forward
        first_eval_idx = max(cfg.min_warmup_obs, MIN_CONDITIONAL_HISTORY_OBS + h + 30)
        matured_cutoffs = h_df["cutoff_index"].to_numpy(dtype=int)
        # Mapa rápido cutoff_index -> fila en h_df
        row_by_cutoff = {int(c_idx): pos for pos, c_idx in enumerate(matured_cutoffs)}

        x_exog_lag_mat = h_df[list(ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS)].to_numpy(dtype=float)
        x_lin_mat = h_df[list(LINEAR_CONDITIONAL_FEATURE_COLUMNS)].to_numpy(dtype=float)
        x_lgb_mat = h_df[list(LGBM_CONDITIONAL_FEATURE_COLUMNS)].to_numpy(dtype=float)
        y_all = h_df["actual_return"].to_numpy(dtype=float)

        refit_anchors = _build_refit_schedule(
            first_cutoff=first_eval_idx,
            n_total=last_idx - h + 1,
            refit_step_obs=cfg.refit_step_obs,
            dev_end_idx=dev_end_idx,
        )

        embargo_cutoffs: set[int] = set()
        # 1. Benchmark incondicional RW (estrictamente ex ante en cada corte)
        for t_idx in range(first_eval_idx, last_idx - h + 1):
            row_pos = row_by_cutoff.get(t_idx)
            if row_pos is None:
                continue
            c_date = obs_dates[t_idx]
            t_date = obs_dates[t_idx + h]
            split = _assign_split(cutoff_idx=t_idx, target_idx=t_idx + h, dev_end_idx=dev_end_idx)
            if split == "embargo":
                embargo_cutoffs.add(t_idx)

            ref_price = float(prices[t_idx])
            act_price = float(prices[t_idx + h])
            act_ret = float(y_all[row_pos])

            matured_end = t_idx - h
            past_rets = np.log(prices[h : matured_end + h + 1] / prices[: matured_end + 1])
            rw_fc = rw_model.predict(
                reference_price_clp=ref_price,
                past_matured_returns=past_rets,
            )
            prediction_records.append(
                {
                    "model_id": "unconditional_rw",
                    "model_name": "Nivel sin cambio (RW incondicional)",
                    "model_version": rw_fc.model_version,
                    "regime": "ex_ante_operational",
                    "horizon_obs": h,
                    "cutoff_index": t_idx,
                    "cutoff_date": c_date,
                    "cutoff_year": c_date.year,
                    "target_date": t_date,
                    "split": split,
                    "is_matured": True,
                    "reference_price_clp": ref_price,
                    "actual_price_clp": act_price,
                    "actual_return": act_ret,
                    "pred_return_q10": rw_fc.pred_return_q10,
                    "pred_return_q50": rw_fc.pred_return_q50,
                    "pred_return_q90": rw_fc.pred_return_q90,
                    "pred_price_q10": rw_fc.pred_price_q10,
                    "pred_price_q50": rw_fc.pred_price_q50,
                    "pred_price_q90": rw_fc.pred_price_q90,
                    "crossing_detected": False,
                }
            )

        # 2. Modelos ML y condicionales por bloques walk-forward (predicción vectorizada por bloque)
        for seg_idx, anchor_t in enumerate(refit_anchors):
            next_anchor = (
                refit_anchors[seg_idx + 1]
                if seg_idx + 1 < len(refit_anchors)
                else (last_idx - h + 1)
            )
            seg_cutoffs = [
                t_idx for t_idx in range(anchor_t, next_anchor) if t_idx in row_by_cutoff
            ]
            if not seg_cutoffs:
                continue

            train_mask = (matured_cutoffs >= MIN_CONDITIONAL_HISTORY_OBS) & (
                matured_cutoffs + h <= anchor_t
            )
            if int(np.sum(train_mask)) < 35:
                continue

            y_tr = y_all[train_mask]
            exog_model = LightGBMQuantileModel(config=cfg.lgbm_config).fit(
                x_exog_lag_mat[train_mask],
                y_tr,
                feature_names=ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS,
            )
            lin_model = LinearQuantileConditionalModel(config=cfg.linear_config).fit(
                x_lin_mat[train_mask],
                y_tr,
                feature_names=LINEAR_CONDITIONAL_FEATURE_COLUMNS,
            )
            lgb_cond_model = LightGBMConditionalModel(config=cfg.lgbm_config).fit(
                x_lgb_mat[train_mask],
                y_tr,
                feature_names=LGBM_CONDITIONAL_FEATURE_COLUMNS,
            )

            seg_rows = [row_by_cutoff[t_idx] for t_idx in seg_cutoffs]
            seg_prices = np.asarray([float(prices[t_idx]) for t_idx in seg_cutoffs], dtype=float)

            exog_fcs = exog_model.predict_batch(x_exog_lag_mat[seg_rows], seg_prices)
            lin_fcs = lin_model.predict_batch(x_lin_mat[seg_rows], seg_prices)
            lgb_fcs = lgb_cond_model.predict_batch(x_lgb_mat[seg_rows], seg_prices)

            for local_i, t_idx in enumerate(seg_cutoffs):
                row_pos = seg_rows[local_i]
                c_date = obs_dates[t_idx]
                t_date = obs_dates[t_idx + h]
                split = _assign_split(
                    cutoff_idx=t_idx, target_idx=t_idx + h, dev_end_idx=dev_end_idx
                )
                ref_price = float(prices[t_idx])
                act_price = float(prices[t_idx + h])
                act_ret = float(y_all[row_pos])

                for model_id, model_name, regime, fc in (
                    (
                        "exogenous_lagged_lgbm",
                        "LightGBM ex ante (endógenas + rezagos Cu/USDG)",
                        "ex_ante_operational",
                        exog_fcs[local_i],
                    ),
                    (
                        "conditional_linear_qr",
                        lin_model.display_name,
                        "conditional_retrospective_oracle",
                        lin_fcs[local_i],
                    ),
                    (
                        "conditional_lgbm_qr",
                        lgb_cond_model.display_name,
                        "conditional_retrospective_oracle",
                        lgb_fcs[local_i],
                    ),
                ):
                    prediction_records.append(
                        {
                            "model_id": model_id,
                            "model_name": model_name,
                            "model_version": fc.model_version,
                            "regime": regime,
                            "horizon_obs": h,
                            "cutoff_index": t_idx,
                            "cutoff_date": c_date,
                            "cutoff_year": c_date.year,
                            "target_date": t_date,
                            "split": split,
                            "is_matured": True,
                            "reference_price_clp": ref_price,
                            "actual_price_clp": act_price,
                            "actual_return": act_ret,
                            "pred_return_q10": fc.pred_return_q10,
                            "pred_return_q50": fc.pred_return_q50,
                            "pred_return_q90": fc.pred_return_q90,
                            "pred_price_q10": fc.pred_price_q10,
                            "pred_price_q50": fc.pred_price_q50,
                            "pred_price_q90": fc.pred_price_q90,
                            "crossing_detected": fc.crossing_detected,
                        }
                    )

        embargo_counts[h] = len(embargo_cutoffs)

        # Ajuste final de modelos interactivos sobre todos los pares maduros disponibles hasta hoy
        final_train_mask = matured_cutoffs >= MIN_CONDITIONAL_HISTORY_OBS
        final_y = y_all[final_train_mask]
        final_lin = LinearQuantileConditionalModel(config=cfg.linear_config).fit(
            x_lin_mat[final_train_mask],
            final_y,
            feature_names=LINEAR_CONDITIONAL_FEATURE_COLUMNS,
        )
        final_lgb = LightGBMConditionalModel(config=cfg.lgbm_config).fit(
            x_lgb_mat[final_train_mask],
            final_y,
            feature_names=LGBM_CONDITIONAL_FEATURE_COLUMNS,
        )

        # Distribución incondicional de referencia al corte más reciente (sin suponer futuro)
        full_past_rets = np.log(prices[h : last_idx + 1] / prices[: last_idx - h + 1])
        latest_rw_fc = rw_model.predict(
            reference_price_clp=float(prices[last_idx]),
            past_matured_returns=full_past_rets,
        )
        uncond_latest_records.append(
            {
                "horizon_obs": h,
                "cutoff_date": last_date,
                "reference_price_clp": float(prices[last_idx]),
                "model_id": "unconditional_rw",
                "model_name": "Referencia incondicional (RW + bandas empíricas)",
                "pred_return_q10": latest_rw_fc.pred_return_q10,
                "pred_return_q50": latest_rw_fc.pred_return_q50,
                "pred_return_q90": latest_rw_fc.pred_return_q90,
                "pred_price_q10": latest_rw_fc.pred_price_q10,
                "pred_price_q50": latest_rw_fc.pred_price_q50,
                "pred_price_q90": latest_rw_fc.pred_price_q90,
            }
        )

        # Estado causal más reciente (fila last_idx)
        latest_state_features = {
            col: float(x_state_all[last_idx, idx])
            for idx, col in enumerate(ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS)
        }

        # Grilla 2D enmascarada por soporte conjunto
        support_eval = ScenarioSupportEvaluator(ep_h, config=cfg.support_config)
        models_for_h: dict[str, ConditionalModelType] = {
            final_lin.model_id: final_lin,
            final_lgb.model_id: final_lgb,
        }
        grid_h = build_response_surface_grid(
            models_for_h,
            support_evaluator=support_eval,
            latest_state=latest_state_features,
            reference_price_clp=float(prices[last_idx]),
            horizon_obs=h,
            grid_points_per_axis=cfg.grid_points_per_axis,
            marginal_quantile_low=cfg.marginal_quantile_low,
            marginal_quantile_high=cfg.marginal_quantile_high,
        )
        grid_frames.append(grid_h)

        fitted_models_by_h[str(h)] = {
            "conditional_linear_qr": final_lin.to_dict(),
            "conditional_lgbm_qr": final_lgb.to_dict(),
            "linear_median_sensitivities": final_lin.median_sensitivities_original_scale(),
        }
        n_train_by_h[str(h)] = int(np.sum(final_train_mask))
        trained_through_by_h[str(h)] = str(h_df.loc[final_train_mask, "target_date"].iloc[-1])

    predictions_df = pd.DataFrame(prediction_records)
    metrics_overall_df = compute_metrics_frame(
        predictions_df,
        group_cols=["split", "horizon_obs", "model_id", "model_name", "regime"],
    )
    metrics_by_year_df = compute_metrics_frame(
        predictions_df,
        group_cols=["split", "horizon_obs", "cutoff_year", "model_id", "model_name", "regime"],
    )
    model_comparison_df = _compute_paired_comparisons(predictions_df, config=cfg)

    # Elegir modelo recomendado por horizonte EXCLUSIVAMENTE en development (cero tuning holdout)
    recommended_by_h: dict[str, str] = {}
    for h in cfg.horizons_obs:
        rec = "conditional_linear_qr"
        if not model_comparison_df.empty:
            dev_cmp = model_comparison_df.loc[
                (model_comparison_df["split"] == "development")
                & (model_comparison_df["horizon_obs"] == h)
                & (model_comparison_df["comparison_id"] == "cond_lgbm_vs_cond_linear")
            ]
            if not dev_cmp.empty and str(dev_cmp.iloc[0]["verdict"]) == "mejora_significativa_ic95":
                rec = "conditional_lgbm_qr"
        recommended_by_h[str(h)] = rec

    # Resumen de cuantiles cruzados
    by_model_cross: dict[str, dict[str, Any]] = {}
    if not predictions_df.empty:
        for mid, grp in predictions_df.groupby("model_id", sort=True):
            total_fc = len(grp)
            crossed = int(grp["crossing_detected"].sum())
            by_model_cross[str(mid)] = {
                "total_forecasts": total_fc,
                "crossings_detected": crossed,
                "crossing_rate_pct": (crossed / total_fc) * 100.0 if total_fc > 0 else 0.0,
            }
    crossing_summary = {
        "correction_method": (
            "Reordenamiento monótono (quantile rearrangement, Chernozhukov et al., 2010)"
        ),
        "by_model": by_model_cross,
    }

    latest_state_features = {
        col: float(x_state_all[last_idx, idx])
        for idx, col in enumerate(ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS)
    }
    latest_state: dict[str, Any] = {
        "cutoff_date": last_date.isoformat(),
        "reference_price_clp": float(prices[last_idx]),
        "reference_copper_usd_lb": float(feat_df["copper_usd_lb"].iloc[last_idx]),
        "reference_global_usd_index": float(feat_df["global_usd_index"].iloc[last_idx]),
        "state_features": latest_state_features,
        "recommended_model_by_horizon": recommended_by_h,
        "n_train_obs_by_horizon": n_train_by_h,
        "trained_through_target_date_by_horizon": trained_through_by_h,
    }

    historical_episodes_df = (
        pd.concat(episodes_frames, ignore_index=True) if episodes_frames else pd.DataFrame()
    )
    unconditional_latest_df = pd.DataFrame(uncond_latest_records)
    response_surface_grid_df = (
        pd.concat(grid_frames, ignore_index=True) if grid_frames else pd.DataFrame()
    )

    fitted_models_payload: dict[str, Any] = {
        "schema_version": 1,
        "scenarios_id": cfg.scenarios_id,
        "data_version": resolved_version,
        "latest_state": latest_state,
        "models_by_horizon": fitted_models_by_h,
    }

    if not math.isfinite(latest_state["reference_price_clp"]):
        msg = "Precio de referencia USD/CLP inválido en el último corte."
        raise ValueError(msg)

    return ConditionalBacktestResult(
        config=cfg,
        data_version=resolved_version,
        predictions_df=predictions_df,
        metrics_overall_df=metrics_overall_df,
        metrics_by_year_df=metrics_by_year_df,
        model_comparison_df=model_comparison_df,
        historical_episodes_df=historical_episodes_df,
        unconditional_latest_df=unconditional_latest_df,
        response_surface_grid_df=response_surface_grid_df,
        fitted_models_payload=fitted_models_payload,
        latest_state=latest_state,
        embargo_counts=embargo_counts,
        crossing_summary=crossing_summary,
    )
