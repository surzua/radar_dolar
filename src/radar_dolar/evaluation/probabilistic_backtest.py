"""Motor de backtest walk-forward y emisión probabilística para Etapa 3.

Evalúa en igualdad de cortes cronológicos y con el mismo embargo de ``h`` observaciones:
- Benchmarks de Etapa 2: ``naive_zero_return`` y ``rolling_median_empirical``.
- Referencia estadística de volatilidad: ``garch_t_volatility`` (distribución Student-t explícita).
- Modelo ML por cuantiles: ``lgbm_quantile`` (con detección y corrección de cruces).
- Clasificadores de eventos de shock (``|retorno a h obs.| > umbral``):
  ``empirical_shock_rate``, ``logistic_shock_calibrated``, ``lgbm_shock_calibrated``
  y probabilidad analítica derivada de ``garch_t_volatility``.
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
from radar_dolar.evaluation.calibration import (
    compute_binary_classification_metrics,
    compute_calibration_curve_frame,
    compute_distribution_calibration_frame,
)
from radar_dolar.evaluation.metrics import compute_metrics_frame
from radar_dolar.features.probabilistic import (
    ACTIVE_FEATURE_COLUMNS,
    MIN_FEATURE_HISTORY_OBS,
    build_causal_feature_matrix,
)
from radar_dolar.forecasts import (
    EmpiricalShockRateBaseline,
    GarchVolatilityModel,
    LightGBMQuantileConfig,
    LightGBMQuantileModel,
    LightGBMShockClassifier,
    LogisticShockClassifier,
    NaiveZeroReturnBenchmark,
    RollingMedianEmpiricalBenchmark,
    ShockClassifierConfig,
    select_alert_threshold_on_dev,
)

DEFAULT_FORECAST_CONFIG_PATH = Path("configs/forecast_v1.toml")
PRIMARY_BENCHMARK_ID = "naive_zero_return"


@dataclass(frozen=True)
class ForecastConfig:
    """Configuración congelada y reproducible del pipeline probabilístico (Etapa 3)."""

    forecast_id: str = "forecast_v1"
    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID
    horizons_obs: tuple[int, ...] = DEFAULT_HORIZONS_OBS
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    rolling_window_obs: int = 252
    min_warmup_obs: int = 252
    refit_step_obs: int = 21
    max_train_window_obs: int = 0
    development_end_date: date = date(2024, 12, 31)
    shock_horizon_obs: int = 5
    shock_threshold_return: float = 0.02
    lgbm_config: LightGBMQuantileConfig = LightGBMQuantileConfig()
    shock_config: ShockClassifierConfig = ShockClassifierConfig()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["development_end_date"] = self.development_end_date.isoformat()
        payload["horizons_obs"] = list(self.horizons_obs)
        payload["quantiles"] = list(self.quantiles)
        return payload


@dataclass(frozen=True)
class ProbabilisticBacktestResult:
    """Artefactos completos de backtest, alertas, calibración y emisión vigente."""

    config: ForecastConfig
    data_version: str
    predictions_df: pd.DataFrame
    metrics_overall_df: pd.DataFrame
    metrics_by_year_df: pd.DataFrame
    latest_forecasts_df: pd.DataFrame
    shock_predictions_df: pd.DataFrame
    shock_metrics_df: pd.DataFrame
    shock_calibration_df: pd.DataFrame
    distribution_calibration_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    benchmark_comparison_df: pd.DataFrame
    crossing_summary: dict[str, Any]
    embargo_counts: dict[int, int]
    shock_decision_thresholds: dict[str, float]


def load_forecast_config(path: Path = DEFAULT_FORECAST_CONFIG_PATH) -> ForecastConfig:
    """Carga la configuración congelada de Etapa 3 desde TOML."""
    if not path.exists():
        return ForecastConfig()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    lgbm_raw = data.get("lgbm_quantile", {})
    shock_raw = data.get("shock_classifier", {})

    lgbm_cfg = LightGBMQuantileConfig(
        n_estimators=int(lgbm_raw.get("n_estimators", 100)),
        learning_rate=float(lgbm_raw.get("learning_rate", 0.05)),
        num_leaves=int(lgbm_raw.get("num_leaves", 8)),
        max_depth=int(lgbm_raw.get("max_depth", 3)),
        min_child_samples=int(lgbm_raw.get("min_child_samples", 30)),
        subsample=float(lgbm_raw.get("subsample", 0.8)),
        subsample_freq=int(lgbm_raw.get("subsample_freq", 1)),
        colsample_bytree=float(lgbm_raw.get("colsample_bytree", 0.8)),
        reg_lambda=float(lgbm_raw.get("reg_lambda", 5.0)),
        random_state=int(lgbm_raw.get("random_state", 42)),
    )
    shock_cfg = ShockClassifierConfig(
        n_estimators=int(shock_raw.get("n_estimators", 80)),
        learning_rate=float(shock_raw.get("learning_rate", 0.05)),
        num_leaves=int(shock_raw.get("num_leaves", 8)),
        max_depth=int(shock_raw.get("max_depth", 3)),
        min_child_samples=int(shock_raw.get("min_child_samples", 25)),
        subsample=float(shock_raw.get("subsample", 0.8)),
        subsample_freq=int(shock_raw.get("subsample_freq", 1)),
        colsample_bytree=float(shock_raw.get("colsample_bytree", 0.8)),
        reg_lambda=float(shock_raw.get("reg_lambda", 5.0)),
        calibration_fraction=float(shock_raw.get("calibration_fraction", 0.25)),
        random_state=int(shock_raw.get("random_state", 42)),
    )

    return ForecastConfig(
        forecast_id=str(data.get("forecast_id", "forecast_v1")),
        series_id=str(data.get("series_id", BCCH_USD_OBSERVADO_SERIES_ID)),
        horizons_obs=tuple(int(h) for h in data.get("horizons_obs", DEFAULT_HORIZONS_OBS)),
        quantiles=tuple(float(q) for q in data.get("quantiles", (0.10, 0.50, 0.90))),
        rolling_window_obs=int(data.get("rolling_window_obs", 252)),
        min_warmup_obs=int(data.get("min_warmup_obs", 252)),
        refit_step_obs=int(data.get("refit_step_obs", 21)),
        max_train_window_obs=int(data.get("max_train_window_obs", 0)),
        development_end_date=date.fromisoformat(
            str(data.get("development_end_date", "2024-12-31"))
        ),
        shock_horizon_obs=int(data.get("shock_horizon_obs", 5)),
        shock_threshold_return=float(data.get("shock_threshold_return", 0.02)),
        lgbm_config=lgbm_cfg,
        shock_config=shock_cfg,
    )


def _assign_split(*, cutoff_idx: int, target_idx: int, dev_end_idx: int) -> str:
    if dev_end_idx < 0:
        return "holdout"
    if cutoff_idx <= dev_end_idx and target_idx <= dev_end_idx:
        return "development"
    if cutoff_idx <= dev_end_idx < target_idx:
        return "embargo"
    return "holdout"


def _build_refit_schedule(
    first_cutoff: int,
    n_total: int,
    refit_step_obs: int,
    dev_end_idx: int,
) -> list[int]:
    """Construye fechas de reentrenamiento respetando el borde desarrollo/holdout y último corte."""
    step = max(1, refit_step_obs)
    anchors = set(range(first_cutoff, n_total, step))
    # Forzar reentrenamiento limpio al iniciar el holdout para no heredar cortes de desarrollo.
    first_holdout = dev_end_idx + 1
    if first_cutoff <= first_holdout < n_total:
        anchors.add(first_holdout)
    # Forzar reentrenamiento en el último corte vigente para emitir el pronóstico más reciente.
    if n_total - 1 >= first_cutoff:
        anchors.add(n_total - 1)
    return sorted(anchors)


def _summarize_benchmark_comparison(metrics_overall_df: pd.DataFrame) -> pd.DataFrame:
    """Compara cada modelo contra el benchmark primario y define la referencia recomendada.

    Principio del roadmap: si un modelo ML no supera al benchmark (menor mean_pinball_loss),
    el producto reporta el resultado de forma explícita y conserva el benchmark como referencia.
    """
    if metrics_overall_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (split, horizon_obs), group in metrics_overall_df.groupby(
        ["split", "horizon_obs"], sort=True
    ):
        bench_rows = group.loc[group["model_id"] == PRIMARY_BENCHMARK_ID]
        if bench_rows.empty:
            continue
        bench = bench_rows.iloc[0]
        best_overall = group.sort_values("mean_pinball_loss", ascending=True).iloc[0]
        bench_pinball = float(bench["mean_pinball_loss"])
        bench_mae = float(bench["mae_clp"])

        for row in group.itertuples(index=False):
            pinball_gain_pct = (
                ((bench_pinball - float(row.mean_pinball_loss)) / bench_pinball) * 100.0
                if bench_pinball > 0.0
                else 0.0
            )
            mae_gain_pct = (
                ((bench_mae - float(row.mae_clp)) / bench_mae) * 100.0 if bench_mae > 0.0 else 0.0
            )
            beats_pinball = bool(float(row.mean_pinball_loss) < bench_pinball - 1e-12)
            rows.append(
                {
                    "split": str(split),
                    "horizon_obs": int(horizon_obs),
                    "model_id": str(row.model_id),
                    "model_name": str(row.model_name),
                    "mean_pinball_loss": float(row.mean_pinball_loss),
                    "mae_clp": float(row.mae_clp),
                    "coverage_80_pct": float(row.coverage_80_pct),
                    "avg_width_clp": float(row.avg_width_clp),
                    "pinball_gain_vs_bench_pct": pinball_gain_pct,
                    "mae_gain_vs_bench_pct": mae_gain_pct,
                    "beats_benchmark_pinball": beats_pinball,
                    "best_model_id": str(best_overall["model_id"]),
                    "recommended_reference_model": (
                        str(best_overall["model_id"])
                        if float(best_overall["mean_pinball_loss"]) < bench_pinball - 1e-12
                        else PRIMARY_BENCHMARK_ID
                    ),
                }
            )
    return pd.DataFrame(rows)


def _run_shock_classification_backtest(
    *,
    cfg: ForecastConfig,
    data_version: str,
    dates: np.ndarray,
    prices: np.ndarray,
    x_matrix: np.ndarray,
    valid_feature_mask: np.ndarray,
    dev_end_idx: int,
    garch_shock_probs_by_cutoff: dict[int, float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Ejecuta el backtest walk-forward del clasificador de shocks ``|r_{t,h}| > umbral``."""
    h = cfg.shock_horizon_obs
    th = cfg.shock_threshold_return
    n_total = len(prices)

    if n_total <= h:
        empty = pd.DataFrame()
        return empty, empty, empty, {}

    horizon_returns = np.log(prices[h:] / prices[:-h])
    shock_labels = (np.abs(horizon_returns) > th).astype(int)

    first_cutoff = max(cfg.min_warmup_obs, MIN_FEATURE_HISTORY_OBS + 40) + h - 1
    if first_cutoff >= n_total:
        empty = pd.DataFrame()
        return empty, empty, empty, {}

    refit_anchors = _build_refit_schedule(first_cutoff, n_total, cfg.refit_step_obs, dev_end_idx)
    emp_model = EmpiricalShockRateBaseline(rolling_window_obs=cfg.rolling_window_obs)
    log_model = LogisticShockClassifier(random_state=cfg.shock_config.random_state)
    lgbm_model = LightGBMShockClassifier(horizon_obs=h, config=cfg.shock_config)

    records: list[dict[str, Any]] = []

    for anchor_idx, start_cutoff in enumerate(refit_anchors):
        end_cutoff_excl = (
            refit_anchors[anchor_idx + 1] if anchor_idx + 1 < len(refit_anchors) else n_total
        )
        matured_end_excl = start_cutoff - h + 1
        train_indices = np.arange(0, matured_end_excl)
        train_mask = valid_feature_mask[train_indices]
        valid_train_idx = train_indices[train_mask]

        if cfg.max_train_window_obs > 0 and valid_train_idx.size > cfg.max_train_window_obs:
            valid_train_idx = valid_train_idx[-cfg.max_train_window_obs :]

        if valid_train_idx.size < 30:
            continue

        x_tr = x_matrix[valid_train_idx]
        y_tr = shock_labels[valid_train_idx]

        emp_model.fit(x_tr, y_tr)
        log_model.fit(x_tr, y_tr)
        lgbm_model.fit(x_tr, y_tr)

        pred_cutoffs = np.arange(start_cutoff, end_cutoff_excl)
        pred_cutoffs = pred_cutoffs[valid_feature_mask[pred_cutoffs]]
        if pred_cutoffs.size == 0:
            continue

        x_pred = x_matrix[pred_cutoffs]
        probs_by_model = [
            (
                emp_model.model_id,
                emp_model.display_name,
                emp_model.model_version,
                emp_model.predict_proba(x_pred),
            ),
            (
                log_model.model_id,
                log_model.display_name,
                log_model.model_version,
                log_model.predict_proba(x_pred),
            ),
            (
                lgbm_model.model_id,
                lgbm_model.display_name,
                lgbm_model.model_version,
                lgbm_model.predict_proba(x_pred),
            ),
        ]

        if garch_shock_probs_by_cutoff:
            garch_probs = np.array(
                [garch_shock_probs_by_cutoff.get(int(c), float("nan")) for c in pred_cutoffs],
                dtype=float,
            )
            if np.any(np.isfinite(garch_probs)):
                probs_by_model.append(
                    (
                        "garch_t_volatility",
                        "GARCH(1,1)-t (prob. analítica de cola)",
                        "1.0.0",
                        garch_probs,
                    )
                )

        for local_i, cutoff_idx in enumerate(pred_cutoffs):
            c_idx = int(cutoff_idx)
            target_idx = c_idx + h
            is_matured = target_idx < n_total
            split = _assign_split(
                cutoff_idx=c_idx,
                target_idx=target_idx,
                dev_end_idx=dev_end_idx,
            )
            cutoff_date = dates[c_idx]
            target_date = dates[target_idx] if is_matured else None
            actual_ret = float(horizon_returns[c_idx]) if is_matured else float("nan")
            actual_shock = int(shock_labels[c_idx]) if is_matured else -1

            for model_id, model_name, model_version, probs in probs_by_model:
                prob_val = float(probs[local_i])
                if not math.isfinite(prob_val):
                    continue
                records.append(
                    {
                        "forecast_id": cfg.forecast_id,
                        "series_id": cfg.series_id,
                        "data_version": data_version,
                        "model_id": model_id,
                        "model_name": model_name,
                        "model_version": model_version,
                        "horizon_obs": h,
                        "shock_threshold_return": th,
                        "cutoff_index": c_idx,
                        "cutoff_date": cutoff_date,
                        "target_date": target_date,
                        "cutoff_year": cutoff_date.year,
                        "split": split,
                        "is_matured": is_matured,
                        "n_train_obs": int(valid_train_idx.size),
                        "reference_price_clp": float(prices[c_idx]),
                        "pred_shock_prob": prob_val,
                        "actual_return": actual_ret,
                        "actual_shock": actual_shock,
                    }
                )

    shock_preds_df = pd.DataFrame(records)
    if shock_preds_df.empty:
        return shock_preds_df, pd.DataFrame(), pd.DataFrame(), {}

    # 1. Elegir umbral de alerta exclusivamente en desarrollo (prohibido ajustar en holdout)
    dev_matured = shock_preds_df.loc[
        shock_preds_df["is_matured"] & (shock_preds_df["split"] == "development")
    ]
    decision_thresholds: dict[str, float] = {}
    for model_id, group in dev_matured.groupby("model_id", sort=True):
        decision_thresholds[str(model_id)] = select_alert_threshold_on_dev(
            group["actual_shock"].to_numpy(dtype=int),
            group["pred_shock_prob"].to_numpy(dtype=float),
        )

    # 2. Calcular métricas por partición y modelo + curva de calibración
    matured_valid = shock_preds_df.loc[
        shock_preds_df["is_matured"] & (shock_preds_df["split"] != "embargo")
    ]
    baseline_brier_by_split: dict[str, float] = {}
    for split, split_group in matured_valid.groupby("split", sort=True):
        emp_sub = split_group.loc[split_group["model_id"] == "empirical_shock_rate"]
        if not emp_sub.empty:
            emp_brier = float(
                np.mean(
                    (
                        emp_sub["pred_shock_prob"].to_numpy(dtype=float)
                        - emp_sub["actual_shock"].to_numpy(dtype=float)
                    )
                    ** 2
                )
            )
            baseline_brier_by_split[str(split)] = emp_brier

    metric_rows: list[dict[str, Any]] = []
    cal_frames: list[pd.DataFrame] = []

    for (split, model_id, model_name), group in matured_valid.groupby(
        ["split", "model_id", "model_name"], sort=True
    ):
        split_str = str(split)
        mid = str(model_id)
        th_dev = decision_thresholds.get(mid, 0.30)
        y_true = group["actual_shock"].to_numpy(dtype=int)
        y_prob = group["pred_shock_prob"].to_numpy(dtype=float)

        metrics = compute_binary_classification_metrics(
            y_true,
            y_prob,
            decision_threshold=th_dev,
            baseline_brier=baseline_brier_by_split.get(split_str),
        )
        metric_rows.append(
            {
                "split": split_str,
                "horizon_obs": h,
                "shock_threshold_return": th,
                "model_id": mid,
                "model_name": str(model_name),
                **metrics,
            }
        )

        cal_df = compute_calibration_curve_frame(y_true, y_prob, n_bins=8)
        if not cal_df.empty:
            cal_df["split"] = split_str
            cal_df["model_id"] = mid
            cal_df["model_name"] = str(model_name)
            cal_frames.append(cal_df)

    shock_metrics_df = pd.DataFrame(metric_rows)
    shock_calibration_df = (
        pd.concat(cal_frames, ignore_index=True) if cal_frames else pd.DataFrame()
    )
    return shock_preds_df, shock_metrics_df, shock_calibration_df, decision_thresholds


def run_probabilistic_backtest(
    series_df: pd.DataFrame,
    *,
    config: ForecastConfig | None = None,
    data_version: str | None = None,
) -> ProbabilisticBacktestResult:
    """Ejecuta el backtest walk-forward completo de Etapa 3 sin filtración temporal."""
    cfg = config or ForecastConfig()
    if series_df.empty:
        msg = "La serie histórica está vacía; no se puede ejecutar el pipeline de Etapa 3."
        raise ValueError(msg)

    work = series_df.copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    work = (
        work.drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )

    resolved_data_version = (
        data_version
        if data_version is not None
        else (
            str(work["version"].iloc[-1])
            if "version" in work.columns and not work["version"].isna().all()
            else "unknown"
        )
    )

    features_df = build_causal_feature_matrix(work)
    dates = features_df["observation_date"].to_numpy()
    prices = features_df["value"].to_numpy(dtype=float)
    daily_returns = np.concatenate([[np.nan], np.diff(np.log(prices))])
    x_matrix = features_df[list(ACTIVE_FEATURE_COLUMNS)].to_numpy(dtype=float)
    valid_feature_mask = np.all(np.isfinite(x_matrix), axis=1)
    n_total = len(prices)

    dev_indices = np.where(dates <= cfg.development_end_date)[0]
    dev_end_idx = int(dev_indices[-1]) if dev_indices.size > 0 else -1

    rw_bench = NaiveZeroReturnBenchmark(rolling_window_obs=cfg.rolling_window_obs)
    med_bench = RollingMedianEmpiricalBenchmark(rolling_window_obs=cfg.rolling_window_obs)

    # Preajustar GARCH(1,1)-t por bloque temporal (compartido entre horizontes porque modela r_1d)
    min_h = min(cfg.horizons_obs)
    base_first_cutoff = max(cfg.min_warmup_obs, MIN_FEATURE_HISTORY_OBS + 40) + min_h - 1
    garch_anchors = (
        _build_refit_schedule(base_first_cutoff, n_total, cfg.refit_step_obs, dev_end_idx)
        if base_first_cutoff < n_total
        else []
    )
    garch_models_by_cutoff: dict[int, tuple[GarchVolatilityModel, float]] = {}
    for anchor_idx, start_c in enumerate(garch_anchors):
        end_c_excl = (
            garch_anchors[anchor_idx + 1] if anchor_idx + 1 < len(garch_anchors) else n_total
        )
        garch = GarchVolatilityModel(max_fit_window_obs=1260)
        # Retornos diarios conocidos hasta start_c: daily_returns[: start_c + 1]
        garch.fit(daily_returns[: start_c + 1])
        # Filtrado causal en una sola pasada para todo el bloque [start_c, end_c_excl)
        sigma2 = garch.next_step_variance(daily_returns[: start_c + 1])
        garch_models_by_cutoff[start_c] = (garch, sigma2)
        assert garch.params_ is not None
        p_garch = garch.params_
        for c in range(start_c + 1, end_c_excl):
            r_c = daily_returns[c]
            r2_c = float(r_c * r_c) if math.isfinite(r_c) else sigma2
            sigma2 = max(p_garch.omega + p_garch.alpha * r2_c + p_garch.beta * sigma2, 1e-10)
            garch_models_by_cutoff[c] = (garch, sigma2)

    records: list[dict[str, Any]] = []
    embargo_counts: dict[int, int] = {}
    importance_rows: list[dict[str, Any]] = []
    garch_shock_probs_by_cutoff: dict[int, float] = {}

    for horizon in cfg.horizons_obs:
        if horizon <= 0:
            msg = f"Horizonte debe ser positivo, recibido: {horizon}"
            raise ValueError(msg)
        if n_total <= horizon:
            embargo_counts[horizon] = 0
            continue

        horizon_returns = np.log(prices[horizon:] / prices[:-horizon])
        first_cutoff = max(cfg.min_warmup_obs, MIN_FEATURE_HISTORY_OBS + 40) + horizon - 1
        if first_cutoff >= n_total:
            embargo_counts[horizon] = 0
            continue

        refit_anchors = _build_refit_schedule(
            first_cutoff, n_total, cfg.refit_step_obs, dev_end_idx
        )
        embargo_cutoffs = 0
        latest_lgbm_model: LightGBMQuantileModel | None = None

        for anchor_idx, start_cutoff in enumerate(refit_anchors):
            end_cutoff_excl = (
                refit_anchors[anchor_idx + 1] if anchor_idx + 1 < len(refit_anchors) else n_total
            )
            matured_end_excl = start_cutoff - horizon + 1
            train_indices = np.arange(0, matured_end_excl)
            valid_train_idx = train_indices[valid_feature_mask[train_indices]]
            if cfg.max_train_window_obs > 0 and valid_train_idx.size > cfg.max_train_window_obs:
                valid_train_idx = valid_train_idx[-cfg.max_train_window_obs :]

            lgbm_model: LightGBMQuantileModel | None = None
            if valid_train_idx.size >= 30:
                lgbm_model = LightGBMQuantileModel(config=cfg.lgbm_config)
                lgbm_model.fit(
                    x_matrix[valid_train_idx],
                    horizon_returns[valid_train_idx],
                    feature_names=ACTIVE_FEATURE_COLUMNS,
                )
                latest_lgbm_model = lgbm_model

            block_cutoffs = np.arange(start_cutoff, end_cutoff_excl)
            block_prices = prices[block_cutoffs]
            lgbm_batch = (
                lgbm_model.predict_batch(x_matrix[block_cutoffs], block_prices)
                if lgbm_model is not None
                else None
            )

            for local_i, c_np in enumerate(block_cutoffs):
                cutoff_idx = int(c_np)
                target_idx = cutoff_idx + horizon
                is_matured = target_idx < n_total
                split = _assign_split(
                    cutoff_idx=cutoff_idx,
                    target_idx=target_idx,
                    dev_end_idx=dev_end_idx,
                )
                if split == "embargo" and is_matured:
                    embargo_cutoffs += 1

                matured_cut_excl = cutoff_idx - horizon + 1
                past_matured = horizon_returns[:matured_cut_excl]
                ref_price = float(prices[cutoff_idx])
                cutoff_date = dates[cutoff_idx]
                target_date = dates[target_idx] if is_matured else None
                actual_price = float(prices[target_idx]) if is_matured else float("nan")
                actual_return = (
                    float(math.log(actual_price / ref_price)) if is_matured else float("nan")
                )

                # 1 y 2. Benchmarks de referencia (Etapa 2)
                for bench in (rw_bench, med_bench):
                    bfc = bench.predict(
                        reference_price_clp=ref_price,
                        past_matured_returns=past_matured,
                    )
                    records.append(
                        {
                            "forecast_id": cfg.forecast_id,
                            "series_id": cfg.series_id,
                            "data_version": resolved_data_version,
                            "model_id": bfc.model_id,
                            "model_name": bench.display_name,
                            "model_version": bfc.model_version,
                            "horizon_obs": horizon,
                            "cutoff_index": cutoff_idx,
                            "cutoff_date": cutoff_date,
                            "target_date": target_date,
                            "cutoff_year": cutoff_date.year,
                            "split": split,
                            "is_matured": is_matured,
                            "n_train_obs": int(past_matured.size),
                            "reference_price_clp": ref_price,
                            "pred_return_q10": bfc.pred_return_q10,
                            "pred_return_q50": bfc.pred_return_q50,
                            "pred_return_q90": bfc.pred_return_q90,
                            "pred_price_q10": bfc.pred_price_q10,
                            "pred_price_q50": bfc.pred_price_q50,
                            "pred_price_q90": bfc.pred_price_q90,
                            "crossing_detected": False,
                            "dist_family": None,
                            "dist_df": float("nan"),
                            "dist_loc": float("nan"),
                            "dist_scale": float("nan"),
                            "actual_price_clp": actual_price,
                            "actual_return": actual_return,
                        }
                    )

                # 3. Modelo estadístico GARCH(1,1)-t (distribución explícita)
                garch_entry = garch_models_by_cutoff.get(cutoff_idx)
                if garch_entry is not None:
                    garch_model, sigma2_1 = garch_entry
                    gfc = garch_model.predict_from_variance(
                        reference_price_clp=ref_price,
                        sigma2_1=sigma2_1,
                        horizon_obs=horizon,
                    )
                    if horizon == cfg.shock_horizon_obs:
                        dist = garch_model.predict_distribution_from_variance(
                            sigma2_1=sigma2_1,
                            horizon_obs=horizon,
                        )
                        garch_shock_probs_by_cutoff[cutoff_idx] = dist.prob_abs_return_exceed(
                            cfg.shock_threshold_return
                        )
                    records.append(
                        {
                            "forecast_id": cfg.forecast_id,
                            "series_id": cfg.series_id,
                            "data_version": resolved_data_version,
                            "model_id": gfc.model_id,
                            "model_name": garch_model.display_name,
                            "model_version": gfc.model_version,
                            "horizon_obs": horizon,
                            "cutoff_index": cutoff_idx,
                            "cutoff_date": cutoff_date,
                            "target_date": target_date,
                            "cutoff_year": cutoff_date.year,
                            "split": split,
                            "is_matured": is_matured,
                            "n_train_obs": int(cutoff_idx),
                            "reference_price_clp": ref_price,
                            "pred_return_q10": gfc.pred_return_q10,
                            "pred_return_q50": gfc.pred_return_q50,
                            "pred_return_q90": gfc.pred_return_q90,
                            "pred_price_q10": gfc.pred_price_q10,
                            "pred_price_q50": gfc.pred_price_q50,
                            "pred_price_q90": gfc.pred_price_q90,
                            "crossing_detected": gfc.crossing_detected,
                            "dist_family": gfc.dist_family,
                            "dist_df": gfc.dist_df,
                            "dist_loc": gfc.dist_loc,
                            "dist_scale": gfc.dist_scale,
                            "actual_price_clp": actual_price,
                            "actual_return": actual_return,
                        }
                    )

                # 4. LightGBM cuantílico (0,10 / 0,50 / 0,90)
                if lgbm_batch is not None and valid_feature_mask[cutoff_idx]:
                    lfc = lgbm_batch[local_i]
                    records.append(
                        {
                            "forecast_id": cfg.forecast_id,
                            "series_id": cfg.series_id,
                            "data_version": resolved_data_version,
                            "model_id": lfc.model_id,
                            "model_name": LightGBMQuantileModel.display_name,
                            "model_version": lfc.model_version,
                            "horizon_obs": horizon,
                            "cutoff_index": cutoff_idx,
                            "cutoff_date": cutoff_date,
                            "target_date": target_date,
                            "cutoff_year": cutoff_date.year,
                            "split": split,
                            "is_matured": is_matured,
                            "n_train_obs": int(valid_train_idx.size),
                            "reference_price_clp": ref_price,
                            "pred_return_q10": lfc.pred_return_q10,
                            "pred_return_q50": lfc.pred_return_q50,
                            "pred_return_q90": lfc.pred_return_q90,
                            "pred_price_q10": lfc.pred_price_q10,
                            "pred_price_q50": lfc.pred_price_q50,
                            "pred_price_q90": lfc.pred_price_q90,
                            "crossing_detected": lfc.crossing_detected,
                            "dist_family": None,
                            "dist_df": float("nan"),
                            "dist_loc": float("nan"),
                            "dist_scale": float("nan"),
                            "actual_price_clp": actual_price,
                            "actual_return": actual_return,
                        }
                    )

        embargo_counts[horizon] = embargo_cutoffs

        if latest_lgbm_model is not None:
            imp = latest_lgbm_model.feature_importances_normalized()
            for feat_name, score in sorted(imp.items(), key=lambda kv: kv[1], reverse=True):
                importance_rows.append(
                    {
                        "horizon_obs": horizon,
                        "model_id": LightGBMQuantileModel.model_id,
                        "feature_name": feat_name,
                        "importance_normalized": score,
                        "interpretation_note": "Descriptiva (ganancia LightGBM); no causal.",
                    }
                )

    predictions_df = pd.DataFrame(records)
    metrics_overall_df = compute_metrics_frame(
        predictions_df,
        group_cols=("split", "horizon_obs", "model_id", "model_name"),
    )
    metrics_by_year_df = compute_metrics_frame(
        predictions_df,
        group_cols=("split", "cutoff_year", "horizon_obs", "model_id", "model_name"),
    )

    latest_cutoff_idx = (
        int(predictions_df["cutoff_index"].max()) if not predictions_df.empty else -1
    )
    latest_forecasts_df = (
        predictions_df.loc[predictions_df["cutoff_index"] == latest_cutoff_idx]
        .sort_values(["horizon_obs", "model_id"])
        .reset_index(drop=True)
        if latest_cutoff_idx >= 0
        else pd.DataFrame()
    )

    # Resumen documentado de detección y corrección de cuantiles cruzados
    crossing_summary: dict[str, Any] = {
        "correction_method": (
            "Reordenamiento monótono (quantile rearrangement, Chernozhukov et al. 2010): "
            "q10 <= q50 <= q90."
        ),
        "by_model": {},
    }
    if not predictions_df.empty:
        for model_id, grp in predictions_df.groupby("model_id", sort=True):
            n_cross = int(grp["crossing_detected"].sum())
            n_all = int(len(grp))
            crossing_summary["by_model"][str(model_id)] = {
                "crossings_detected": n_cross,
                "total_forecasts": n_all,
                "crossing_rate_pct": round((n_cross / n_all) * 100.0, 3) if n_all > 0 else 0.0,
            }

    dist_calibration_df = compute_distribution_calibration_frame(
        predictions_df,
        shock_threshold_return=cfg.shock_threshold_return,
    )
    benchmark_comparison_df = _summarize_benchmark_comparison(metrics_overall_df)
    feature_importance_df = pd.DataFrame(importance_rows)

    (
        shock_predictions_df,
        shock_metrics_df,
        shock_calibration_df,
        shock_decision_thresholds,
    ) = _run_shock_classification_backtest(
        cfg=cfg,
        data_version=resolved_data_version,
        dates=dates,
        prices=prices,
        x_matrix=x_matrix,
        valid_feature_mask=valid_feature_mask,
        dev_end_idx=dev_end_idx,
        garch_shock_probs_by_cutoff=garch_shock_probs_by_cutoff,
    )

    return ProbabilisticBacktestResult(
        config=cfg,
        data_version=resolved_data_version,
        predictions_df=predictions_df,
        metrics_overall_df=metrics_overall_df,
        metrics_by_year_df=metrics_by_year_df,
        latest_forecasts_df=latest_forecasts_df,
        shock_predictions_df=shock_predictions_df,
        shock_metrics_df=shock_metrics_df,
        shock_calibration_df=shock_calibration_df,
        distribution_calibration_df=dist_calibration_df,
        feature_importance_df=feature_importance_df,
        benchmark_comparison_df=benchmark_comparison_df,
        crossing_summary=crossing_summary,
        embargo_counts=embargo_counts,
        shock_decision_thresholds=shock_decision_thresholds,
    )


def compute_latest_cutoff_forecasts(
    series_df: pd.DataFrame,
    *,
    config: ForecastConfig | None = None,
    data_version: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula únicamente los pronósticos y alertas de shock para el último corte vigente.

    Reproduce exactamente el corte ``n_total - 1`` de ``run_probabilistic_backtest`` sin
    re-ejecutar el walk-forward histórico completo (ideal para refresco diario liviano).
    """
    cfg = config or ForecastConfig()
    if series_df.empty or not {"observation_date", "value"}.issubset(series_df.columns):
        return pd.DataFrame(), pd.DataFrame()

    work = series_df.copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.dropna(subset=["observation_date", "value"])
    work = work.loc[work["value"] > 0.0]
    work = (
        work.drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )
    if work.empty:
        return pd.DataFrame(), pd.DataFrame()

    resolved_data_version = (
        data_version
        if data_version is not None
        else (
            str(work["version"].iloc[-1])
            if "version" in work.columns and not work["version"].isna().all()
            else "unknown"
        )
    )

    features_df = build_causal_feature_matrix(work)
    dates = features_df["observation_date"].to_numpy()
    prices = features_df["value"].to_numpy(dtype=float)
    daily_returns = np.concatenate([[np.nan], np.diff(np.log(prices))])
    x_matrix = features_df[list(ACTIVE_FEATURE_COLUMNS)].to_numpy(dtype=float)
    valid_feature_mask = np.all(np.isfinite(x_matrix), axis=1)
    n_total = len(prices)
    cutoff_idx = n_total - 1
    ref_price = float(prices[cutoff_idx])
    cutoff_date = dates[cutoff_idx]

    dev_indices = np.where(dates <= cfg.development_end_date)[0]
    dev_end_idx = int(dev_indices[-1]) if dev_indices.size > 0 else -1

    rw_bench = NaiveZeroReturnBenchmark(rolling_window_obs=cfg.rolling_window_obs)
    med_bench = RollingMedianEmpiricalBenchmark(rolling_window_obs=cfg.rolling_window_obs)

    min_h = min(cfg.horizons_obs)
    base_first_cutoff = max(cfg.min_warmup_obs, MIN_FEATURE_HISTORY_OBS + 40) + min_h - 1
    garch_model: GarchVolatilityModel | None = None
    sigma2_1 = float("nan")
    if cutoff_idx >= base_first_cutoff:
        garch_model = GarchVolatilityModel(max_fit_window_obs=1260)
        garch_model.fit(daily_returns[: cutoff_idx + 1])
        sigma2_1 = garch_model.next_step_variance(daily_returns[: cutoff_idx + 1])

    records: list[dict[str, Any]] = []
    garch_shock_prob = float("nan")

    for horizon in cfg.horizons_obs:
        if horizon <= 0:
            msg = f"Horizonte debe ser positivo, recibido: {horizon}"
            raise ValueError(msg)
        first_cutoff = max(cfg.min_warmup_obs, MIN_FEATURE_HISTORY_OBS + 40) + horizon - 1
        if n_total <= horizon or cutoff_idx < first_cutoff:
            continue

        horizon_returns = np.log(prices[horizon:] / prices[:-horizon])
        matured_cut_excl = cutoff_idx - horizon + 1
        past_matured = horizon_returns[:matured_cut_excl]
        h_split = _assign_split(
            cutoff_idx=cutoff_idx,
            target_idx=cutoff_idx + horizon,
            dev_end_idx=dev_end_idx,
        )

        # 1 y 2. Benchmarks de referencia
        for bench in (rw_bench, med_bench):
            bfc = bench.predict(
                reference_price_clp=ref_price,
                past_matured_returns=past_matured,
            )
            records.append(
                {
                    "forecast_id": cfg.forecast_id,
                    "series_id": cfg.series_id,
                    "data_version": resolved_data_version,
                    "model_id": bfc.model_id,
                    "model_name": bench.display_name,
                    "model_version": bfc.model_version,
                    "horizon_obs": horizon,
                    "cutoff_index": cutoff_idx,
                    "cutoff_date": cutoff_date,
                    "target_date": None,
                    "cutoff_year": cutoff_date.year,
                    "split": h_split,
                    "is_matured": False,
                    "n_train_obs": int(past_matured.size),
                    "reference_price_clp": ref_price,
                    "pred_return_q10": bfc.pred_return_q10,
                    "pred_return_q50": bfc.pred_return_q50,
                    "pred_return_q90": bfc.pred_return_q90,
                    "pred_price_q10": bfc.pred_price_q10,
                    "pred_price_q50": bfc.pred_price_q50,
                    "pred_price_q90": bfc.pred_price_q90,
                    "crossing_detected": False,
                    "dist_family": None,
                    "dist_df": float("nan"),
                    "dist_loc": float("nan"),
                    "dist_scale": float("nan"),
                    "actual_price_clp": float("nan"),
                    "actual_return": float("nan"),
                }
            )

        # 3. GARCH(1,1)-t
        if garch_model is not None and math.isfinite(sigma2_1):
            gfc = garch_model.predict_from_variance(
                reference_price_clp=ref_price,
                sigma2_1=sigma2_1,
                horizon_obs=horizon,
            )
            if horizon == cfg.shock_horizon_obs:
                dist = garch_model.predict_distribution_from_variance(
                    sigma2_1=sigma2_1,
                    horizon_obs=horizon,
                )
                garch_shock_prob = dist.prob_abs_return_exceed(cfg.shock_threshold_return)
            records.append(
                {
                    "forecast_id": cfg.forecast_id,
                    "series_id": cfg.series_id,
                    "data_version": resolved_data_version,
                    "model_id": gfc.model_id,
                    "model_name": garch_model.display_name,
                    "model_version": gfc.model_version,
                    "horizon_obs": horizon,
                    "cutoff_index": cutoff_idx,
                    "cutoff_date": cutoff_date,
                    "target_date": None,
                    "cutoff_year": cutoff_date.year,
                    "split": h_split,
                    "is_matured": False,
                    "n_train_obs": int(cutoff_idx),
                    "reference_price_clp": ref_price,
                    "pred_return_q10": gfc.pred_return_q10,
                    "pred_return_q50": gfc.pred_return_q50,
                    "pred_return_q90": gfc.pred_return_q90,
                    "pred_price_q10": gfc.pred_price_q10,
                    "pred_price_q50": gfc.pred_price_q50,
                    "pred_price_q90": gfc.pred_price_q90,
                    "crossing_detected": gfc.crossing_detected,
                    "dist_family": gfc.dist_family,
                    "dist_df": gfc.dist_df,
                    "dist_loc": gfc.dist_loc,
                    "dist_scale": gfc.dist_scale,
                    "actual_price_clp": float("nan"),
                    "actual_return": float("nan"),
                }
            )

        # 4. LightGBM cuantílico
        train_indices = np.arange(0, matured_cut_excl)
        valid_train_idx = train_indices[valid_feature_mask[train_indices]]
        if cfg.max_train_window_obs > 0 and valid_train_idx.size > cfg.max_train_window_obs:
            valid_train_idx = valid_train_idx[-cfg.max_train_window_obs :]

        if valid_train_idx.size >= 30 and valid_feature_mask[cutoff_idx]:
            lgbm_model = LightGBMQuantileModel(config=cfg.lgbm_config)
            lgbm_model.fit(
                x_matrix[valid_train_idx],
                horizon_returns[valid_train_idx],
                feature_names=ACTIVE_FEATURE_COLUMNS,
            )
            lfc = lgbm_model.predict_batch(
                x_matrix[cutoff_idx : cutoff_idx + 1],
                np.array([ref_price], dtype=float),
            )[0]
            records.append(
                {
                    "forecast_id": cfg.forecast_id,
                    "series_id": cfg.series_id,
                    "data_version": resolved_data_version,
                    "model_id": lfc.model_id,
                    "model_name": LightGBMQuantileModel.display_name,
                    "model_version": lfc.model_version,
                    "horizon_obs": horizon,
                    "cutoff_index": cutoff_idx,
                    "cutoff_date": cutoff_date,
                    "target_date": None,
                    "cutoff_year": cutoff_date.year,
                    "split": h_split,
                    "is_matured": False,
                    "n_train_obs": int(valid_train_idx.size),
                    "reference_price_clp": ref_price,
                    "pred_return_q10": lfc.pred_return_q10,
                    "pred_return_q50": lfc.pred_return_q50,
                    "pred_return_q90": lfc.pred_return_q90,
                    "pred_price_q10": lfc.pred_price_q10,
                    "pred_price_q50": lfc.pred_price_q50,
                    "pred_price_q90": lfc.pred_price_q90,
                    "crossing_detected": lfc.crossing_detected,
                    "dist_family": None,
                    "dist_df": float("nan"),
                    "dist_loc": float("nan"),
                    "dist_scale": float("nan"),
                    "actual_price_clp": float("nan"),
                    "actual_return": float("nan"),
                }
            )

    latest_forecasts_df = (
        pd.DataFrame(records).sort_values(["horizon_obs", "model_id"]).reset_index(drop=True)
        if records
        else pd.DataFrame()
    )

    # Clasificadores de shock para el último corte
    shock_records: list[dict[str, Any]] = []
    h_shock = cfg.shock_horizon_obs
    th = cfg.shock_threshold_return
    shock_first_cutoff = max(cfg.min_warmup_obs, MIN_FEATURE_HISTORY_OBS + 40) + h_shock - 1
    if n_total > h_shock and cutoff_idx >= shock_first_cutoff and valid_feature_mask[cutoff_idx]:
        shock_returns = np.log(prices[h_shock:] / prices[:-h_shock])
        shock_labels = (np.abs(shock_returns) > th).astype(int)
        matured_end_excl = cutoff_idx - h_shock + 1
        train_idx = np.arange(0, matured_end_excl)
        valid_shock_train = train_idx[valid_feature_mask[train_idx]]
        if cfg.max_train_window_obs > 0 and valid_shock_train.size > cfg.max_train_window_obs:
            valid_shock_train = valid_shock_train[-cfg.max_train_window_obs :]

        if valid_shock_train.size >= 30:
            x_tr = x_matrix[valid_shock_train]
            y_tr = shock_labels[valid_shock_train]
            x_pred = x_matrix[cutoff_idx : cutoff_idx + 1]

            emp_model = EmpiricalShockRateBaseline(rolling_window_obs=cfg.rolling_window_obs)
            log_model = LogisticShockClassifier(random_state=cfg.shock_config.random_state)
            lgbm_shock = LightGBMShockClassifier(horizon_obs=h_shock, config=cfg.shock_config)
            emp_model.fit(x_tr, y_tr)
            log_model.fit(x_tr, y_tr)
            lgbm_shock.fit(x_tr, y_tr)

            probs_by_model: list[tuple[str, str, str, float]] = [
                (
                    emp_model.model_id,
                    emp_model.display_name,
                    emp_model.model_version,
                    float(emp_model.predict_proba(x_pred)[0]),
                ),
                (
                    log_model.model_id,
                    log_model.display_name,
                    log_model.model_version,
                    float(log_model.predict_proba(x_pred)[0]),
                ),
                (
                    lgbm_shock.model_id,
                    lgbm_shock.display_name,
                    lgbm_shock.model_version,
                    float(lgbm_shock.predict_proba(x_pred)[0]),
                ),
            ]
            if math.isfinite(garch_shock_prob):
                probs_by_model.append(
                    (
                        "garch_t_volatility",
                        "GARCH(1,1)-t (prob. analítica de cola)",
                        "1.0.0",
                        float(garch_shock_prob),
                    )
                )

            shock_split = _assign_split(
                cutoff_idx=cutoff_idx,
                target_idx=cutoff_idx + h_shock,
                dev_end_idx=dev_end_idx,
            )
            for model_id, model_name, model_version, prob_val in probs_by_model:
                if not math.isfinite(prob_val):
                    continue
                shock_records.append(
                    {
                        "forecast_id": cfg.forecast_id,
                        "series_id": cfg.series_id,
                        "data_version": resolved_data_version,
                        "model_id": model_id,
                        "model_name": model_name,
                        "model_version": model_version,
                        "horizon_obs": h_shock,
                        "shock_threshold_return": th,
                        "cutoff_index": cutoff_idx,
                        "cutoff_date": cutoff_date,
                        "target_date": None,
                        "cutoff_year": cutoff_date.year,
                        "split": shock_split,
                        "is_matured": False,
                        "n_train_obs": int(valid_shock_train.size),
                        "reference_price_clp": ref_price,
                        "pred_shock_prob": prob_val,
                        "actual_return": float("nan"),
                        "actual_shock": -1,
                    }
                )

    latest_shock_df = pd.DataFrame(shock_records)
    return latest_forecasts_df, latest_shock_df
