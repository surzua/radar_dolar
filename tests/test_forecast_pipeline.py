"""Pruebas de backtest walk-forward anti-filtración, embargo y artefactos (Etapa 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from radar_dolar.evaluation import (
    ForecastConfig,
    compute_latest_cutoff_forecasts,
    load_forecast_config,
    run_probabilistic_backtest,
)
from radar_dolar.forecasts import LightGBMQuantileConfig, ShockClassifierConfig
from radar_dolar.pipelines import (
    HistoryLoadOutcome,
    get_forecasts_with_fallback,
    load_forecast_artifacts,
    refresh_latest_forecasts_lightweight,
    save_forecast_artifacts,
)


def _synthetic_fx_series(n: int = 240, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n).date
    returns = rng.normal(loc=0.0, scale=0.011, size=n)
    prices = 920.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "series_id": "F073.TCO.PRE.Z.D",
            "observation_date": dates,
            "value": prices,
            "unit": "CLP/USD",
            "source": "BCCh",
            "version": "v_stage3_test",
        }
    )


def _fast_config(dev_end_date) -> ForecastConfig:
    return ForecastConfig(
        forecast_id="forecast_test",
        horizons_obs=(1, 5),
        rolling_window_obs=60,
        min_warmup_obs=60,
        refit_step_obs=25,
        development_end_date=dev_end_date,
        shock_horizon_obs=5,
        shock_threshold_return=0.018,
        lgbm_config=LightGBMQuantileConfig(n_estimators=20, min_child_samples=15, random_state=42),
        shock_config=ShockClassifierConfig(n_estimators=20, min_child_samples=15, random_state=42),
    )


def test_probabilistic_backtest_enforces_embargo_and_no_holdout_leakage() -> None:
    df = _synthetic_fx_series(240)
    dev_end = df["observation_date"].iloc[175]
    cfg = _fast_config(dev_end)

    res_base = run_probabilistic_backtest(df, config=cfg, data_version="v1")

    # Embargo exacto de h observaciones en el borde desarrollo/holdout
    assert res_base.embargo_counts == {1: 1, 5: 5}
    assert set(res_base.predictions_df["model_id"].unique()) == {
        "naive_zero_return",
        "rolling_median_empirical",
        "garch_t_volatility",
        "lgbm_quantile",
    }
    assert not res_base.latest_forecasts_df.empty
    assert not res_base.shock_metrics_df.empty
    assert not res_base.distribution_calibration_df.empty
    assert not res_base.benchmark_comparison_df.empty
    assert not res_base.feature_importance_df.empty

    # Modificar drásticamente precios del periodo holdout NO debe cambiar predicciones de desarrollo
    df_perturbed = df.copy()
    df_perturbed.loc[176:, "value"] *= 3.0
    res_pert = run_probabilistic_backtest(df_perturbed, config=cfg, data_version="v1")

    dev_base = (
        res_base.predictions_df.loc[res_base.predictions_df["split"] == "development"]
        .sort_values(["horizon_obs", "model_id", "cutoff_index"])
        .reset_index(drop=True)
    )
    dev_pert = (
        res_pert.predictions_df.loc[res_pert.predictions_df["split"] == "development"]
        .sort_values(["horizon_obs", "model_id", "cutoff_index"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        dev_base[["pred_return_q10", "pred_return_q50", "pred_return_q90"]],
        dev_pert[["pred_return_q10", "pred_return_q50", "pred_return_q90"]],
        atol=1e-12,
    )
    assert res_base.shock_decision_thresholds == res_pert.shock_decision_thresholds


def test_save_load_and_precomputed_reuse_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _synthetic_fx_series(220)
    cfg = _fast_config(df["observation_date"].iloc[165])
    result = run_probabilistic_backtest(df, config=cfg, data_version="v_rt")

    artifacts_dir = tmp_path / "forecast_v1"
    manifest = save_forecast_artifacts(result, artifacts_dir=artifacts_dir)
    assert manifest["forecast_id"] == "forecast_test"

    loaded = load_forecast_artifacts(artifacts_dir=artifacts_dir)
    assert loaded is not None
    assert len(loaded.predictions_df) == len(result.predictions_df)
    assert len(loaded.shock_metrics_df) == len(result.shock_metrics_df)

    # Verificar que get_forecasts_with_fallback reutiliza artefactos precalculados vigentes
    monkeypatch.setattr(
        "radar_dolar.pipelines.run_forecasts.get_usd_clp_history_with_fallback",
        lambda **_: HistoryLoadOutcome(
            df=df,
            metadata={"version": "v_rt"},
            mode="live",
            message="ok",
        ),
    )
    outcome = get_forecasts_with_fallback(
        config=cfg,
        artifacts_dir=artifacts_dir,
        force_recompute=False,
    )
    assert outcome.mode == "precomputed"
    assert outcome.artifacts is not None

    # Verificar que allow_live_retrain=False sirve artefactos sin llamar a la API BCCh
    monkeypatch.setattr(
        "radar_dolar.pipelines.run_forecasts.get_usd_clp_history_with_fallback",
        lambda **_: pytest.fail("No debería consultar BCCh ni reentrenar en modo precomputed."),
    )
    fast_outcome = get_forecasts_with_fallback(
        config=cfg,
        artifacts_dir=artifacts_dir,
        force_recompute=False,
        allow_live_retrain=False,
    )
    assert fast_outcome.mode == "precomputed"
    assert fast_outcome.artifacts is not None


def test_load_frozen_forecast_toml_config() -> None:
    cfg = load_forecast_config(Path("configs/forecast_v1.toml"))
    assert cfg.forecast_id == "forecast_v1"
    assert cfg.horizons_obs == (1, 5, 20)
    assert cfg.shock_horizon_obs == 5
    assert cfg.shock_threshold_return == pytest.approx(0.02)


def test_lightweight_latest_forecasts_match_full_backtest_and_preserve_history(
    tmp_path: Path,
) -> None:
    df_full = _synthetic_fx_series(220)
    df_prev = df_full.iloc[:-1].reset_index(drop=True)
    dev_end = df_prev["observation_date"].iloc[165]
    cfg = _fast_config(dev_end)

    # 1. Paridad numérica exacta en el último corte frente al backtest completo
    full_res = run_probabilistic_backtest(df_full, config=cfg, data_version="v_full")
    light_latest, light_shocks = compute_latest_cutoff_forecasts(
        df_full,
        config=cfg,
        data_version="v_full",
    )
    cols = ["horizon_obs", "model_id", "pred_return_q10", "pred_return_q50", "pred_return_q90"]
    pd.testing.assert_frame_equal(
        full_res.latest_forecasts_df[cols].reset_index(drop=True),
        light_latest[cols].reset_index(drop=True),
        atol=1e-12,
    )
    full_last_shocks = (
        full_res.shock_predictions_df.loc[
            full_res.shock_predictions_df["cutoff_index"]
            == full_res.shock_predictions_df["cutoff_index"].max()
        ]
        .sort_values("model_id")
        .reset_index(drop=True)
    )
    light_shocks_sorted = light_shocks.sort_values("model_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        full_last_shocks[["model_id", "pred_shock_prob"]],
        light_shocks_sorted[["model_id", "pred_shock_prob"]],
        atol=1e-12,
    )

    # 2. Refresco diario liviano actualiza latest_forecasts + manifest sin tocar predictions.parquet
    prev_res = run_probabilistic_backtest(df_prev, config=cfg, data_version="v_prev")
    artifacts_dir = tmp_path / "forecast_v1"
    save_forecast_artifacts(prev_res, artifacts_dir=artifacts_dir)
    preds_path = artifacts_dir / "predictions.parquet"
    preds_bytes_before = preds_path.read_bytes()

    outcome = refresh_latest_forecasts_lightweight(
        config=cfg,
        artifacts_dir=artifacts_dir,
        history_outcome=HistoryLoadOutcome(
            df=df_full,
            metadata={"version": "v_new_day"},
            mode="live",
            message="ok",
        ),
    )
    assert outcome.mode == "live"
    assert outcome.artifacts is not None
    assert outcome.artifacts.manifest["refresh_mode"] == "daily_light"
    assert (
        outcome.artifacts.manifest["latest_cutoff_date"]
        == df_full["observation_date"].iloc[-1].isoformat()
    )
    assert (
        outcome.artifacts.manifest["backtest_last_full_cutoff_date"]
        == df_prev["observation_date"].iloc[-1].isoformat()
    )
    assert preds_path.read_bytes() == preds_bytes_before
