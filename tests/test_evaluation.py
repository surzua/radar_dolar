"""Pruebas de evaluación temporal, embargo, métricas y ausencia de data leakage."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from radar_dolar.evaluation import (
    TournamentConfig,
    load_tournament_config,
    pinball_loss,
    run_benchmark_backtest,
)


def _synthetic_usd_clp_series(n_days: int = 160, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2024-07-01", periods=n_days).date
    log_rets = rng.normal(loc=0.0003, scale=0.007, size=n_days)
    prices = 950.0 * np.exp(np.cumsum(log_rets))
    return pd.DataFrame(
        {
            "series_id": "F073.TCO.PRE.Z.D",
            "observation_date": dates,
            "value": prices,
            "unit": "CLP/USD",
            "source": "BCCh",
            "version": "v_test",
        }
    )


def test_pinball_loss_matches_known_values() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 2.0])
    # Para q=0.50: errores = [-1, 0, +1] -> pinball = [0.5, 0.0, 0.5] -> media = 1/3
    assert pinball_loss(y_true, y_pred, 0.50) == pytest.approx(1.0 / 3.0)
    # Para q=0.10: diff=-1 -> (-0.9)*(-1)=0.9; diff=0 -> 0; diff=+1 -> 0.1*1=0.1 -> media=1/3
    assert pinball_loss(y_true, y_pred, 0.10) == pytest.approx(1.0 / 3.0)


def test_backtest_enforces_embargo_and_prevents_future_data_leakage() -> None:
    df = _synthetic_usd_clp_series(n_days=160)
    split_date = df["observation_date"].iloc[110]
    cfg = TournamentConfig(
        horizons_obs=(1, 5, 20),
        rolling_window_obs=30,
        min_warmup_obs=30,
        development_end_date=split_date,
    )

    result = run_benchmark_backtest(df, config=cfg)

    # 1. Embargo exacto de h observaciones cruzando development_end_date.
    assert result.embargo_counts == {1: 1, 5: 5, 20: 20}

    preds = result.predictions_df
    dev_matured = preds.loc[(preds["split"] == "development") & preds["is_matured"]]
    holdout_matured = preds.loc[(preds["split"] == "holdout") & preds["is_matured"]]

    assert not dev_matured.empty
    assert not holdout_matured.empty
    # Ningún target de desarrollo excede development_end_date.
    assert (dev_matured["target_date"] <= split_date).all()
    # Ningún corte de holdout ocurre en o antes de development_end_date.
    assert (holdout_matured["cutoff_date"] > split_date).all()
    # Ninguna fila en embargo aparece en métricas agregadas.
    assert "embargo" not in set(result.metrics_overall_df["split"].unique())

    # 2. Prueba estricta anti-leakage: perturbar fuertemente precios posteriores a un corte t
    # NO debe modificar en absoluto los pronósticos emitidos en o antes del corte t.
    cutoff_check_idx = 100
    df_perturbed = df.copy()
    df_perturbed.loc[df_perturbed.index > cutoff_check_idx, "value"] *= 5.0

    perturbed_result = run_benchmark_backtest(df_perturbed, config=cfg)
    cols = ["pred_return_q10", "pred_return_q50", "pred_return_q90", "pred_price_q50"]

    before_orig = preds.loc[preds["cutoff_index"] <= cutoff_check_idx, cols].reset_index(drop=True)
    before_pert = perturbed_result.predictions_df.loc[
        perturbed_result.predictions_df["cutoff_index"] <= cutoff_check_idx, cols
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(before_orig, before_pert)


def test_metrics_overall_contains_required_roadmap_columns() -> None:
    df = _synthetic_usd_clp_series(n_days=140)
    cfg = TournamentConfig(
        horizons_obs=(1, 5),
        rolling_window_obs=25,
        min_warmup_obs=25,
        development_end_date=df["observation_date"].iloc[90],
    )
    result = run_benchmark_backtest(df, config=cfg)

    required_cols = {
        "split",
        "horizon_obs",
        "model_id",
        "n_obs",
        "mae_clp",
        "median_ae_clp",
        "mae_return_pct",
        "median_ae_return_pct",
        "pinball_q10",
        "pinball_q50",
        "pinball_q90",
        "mean_pinball_loss",
        "coverage_80_pct",
        "avg_width_clp",
        "avg_width_pct",
    }
    assert required_cols.issubset(result.metrics_overall_df.columns)
    assert (result.metrics_overall_df["n_obs"] > 0).all()
    assert (result.metrics_overall_df["avg_width_clp"] >= 0).all()


def test_load_default_tournament_toml_config() -> None:
    cfg = load_tournament_config()
    assert cfg.tournament_id == "tournament_v1"
    assert cfg.horizons_obs == (1, 5, 20)
    assert cfg.development_end_date == date(2024, 12, 31)
