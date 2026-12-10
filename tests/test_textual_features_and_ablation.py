"""Pruebas anti-filtración de features textuales, block bootstrap y Ablation (Etapa 5)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from radar_dolar.evaluation import (
    AblationConfig,
    load_ablation_config,
    moving_block_bootstrap_diff_ci,
    run_ablation_experiment,
)
from radar_dolar.features import TEXTUAL_FEATURE_COLUMNS, build_causal_textual_feature_matrix
from radar_dolar.forecasts import LightGBMQuantileConfig, ShockClassifierConfig


def _synthetic_series(n: int = 230, seed: int = 33) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n).date
    prices = 940.0 * np.exp(np.cumsum(rng.normal(0.0, 0.011, size=n)))
    return pd.DataFrame(
        {
            "series_id": "F073.TCO.PRE.Z.D",
            "observation_date": dates,
            "value": prices,
            "unit": "CLP/USD",
            "source": "BCCh",
            "version": "v_ablation_test",
        }
    )


def _synthetic_extractions(dates: np.ndarray) -> pd.DataFrame:
    rows = []
    for idx in range(20, len(dates), 15):
        d = dates[idx]
        rows.append(
            {
                "event_id": f"evt_{idx}",
                "available_cutoff_date": d,
                "available_at": f"{d.isoformat()}T21:00:00+00:00",
                "topic": "politica_monetaria_fed" if idx % 30 == 0 else "politica_monetaria_bcch",
                "direction_hypothesis": "upward_usd" if idx % 45 == 0 else "downward_usd",
            }
        )
    return pd.DataFrame(rows)


def test_textual_features_have_zero_future_event_leakage() -> None:
    series_df = _synthetic_series(100)
    dates = series_df["observation_date"].to_numpy()
    base_ext = _synthetic_extractions(dates)

    # Agregar evento masivo estrictamente después del índice 50
    future_date: date = dates[60]
    future_event = pd.DataFrame(
        [
            {
                "event_id": "evt_future_shock",
                "available_cutoff_date": future_date,
                "available_at": f"{future_date.isoformat()}T21:00:00+00:00",
                "topic": "intervencion_cambiaria",
                "direction_hypothesis": "downward_usd",
            }
        ]
    )
    pert_ext = pd.concat([base_ext, future_event], ignore_index=True)

    f_base = build_causal_textual_feature_matrix(series_df, base_ext)
    f_pert = build_causal_textual_feature_matrix(series_df, pert_ext)

    pd.testing.assert_frame_equal(
        f_base.iloc[:60][list(TEXTUAL_FEATURE_COLUMNS)],
        f_pert.iloc[:60][list(TEXTUAL_FEATURE_COLUMNS)],
    )
    assert f_pert.loc[60, "evt_has_intervention_20d"] == 1.0


def test_moving_block_bootstrap_detects_clear_improvement() -> None:
    rng = np.random.default_rng(7)
    ref = np.full(120, 0.010) + rng.normal(0.0, 0.001, size=120)
    cand = ref - 0.003
    point, lo, hi = moving_block_bootstrap_diff_ci(
        cand, ref, block_size=5, n_replicates=200, seed=42
    )
    assert point == pytest.approx(-0.003, abs=1e-6)
    assert hi < 0.0
    assert lo <= point <= hi


def test_ablation_experiment_runs_with_embargo_and_no_holdout_leakage() -> None:
    df = _synthetic_series(230)
    dates = df["observation_date"].to_numpy()
    ext_df = _synthetic_extractions(dates)
    dev_end = dates[170]

    cfg = AblationConfig(
        ablation_id="ablation_test",
        horizons_obs=(1, 5),
        rolling_window_obs=60,
        min_warmup_obs=60,
        refit_step_obs=30,
        development_end_date=dev_end,
        shock_horizon_obs=5,
        shock_threshold_return=0.018,
        bootstrap_replicates=100,
        lgbm_config=LightGBMQuantileConfig(n_estimators=20, min_child_samples=15, random_state=42),
        shock_config=ShockClassifierConfig(n_estimators=20, min_child_samples=15, random_state=42),
    )
    res_base = run_ablation_experiment(df, ext_df, config=cfg, data_version="v_test")
    assert res_base.embargo_counts == {1: 1, 5: 5}
    assert set(res_base.metrics_overall_df["arm"].unique()) == {
        "baseline",
        "financial_only",
        "financial_plus_text",
    }
    assert not res_base.ablation_comparison_df.empty
    assert not res_base.shock_comparison_df.empty

    # Alterar eventos y precios de holdout no debe cambiar predicciones de desarrollo
    df_pert = df.copy()
    df_pert.loc[171:, "value"] *= 2.0
    res_pert = run_ablation_experiment(df_pert, ext_df, config=cfg, data_version="v_test")

    dev_a = (
        res_base.predictions_df.loc[res_base.predictions_df["split"] == "development"]
        .sort_values(["horizon_obs", "model_id", "cutoff_index"])
        .reset_index(drop=True)
    )
    dev_b = (
        res_pert.predictions_df.loc[res_pert.predictions_df["split"] == "development"]
        .sort_values(["horizon_obs", "model_id", "cutoff_index"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        dev_a[["pred_return_q10", "pred_return_q50", "pred_return_q90"]],
        dev_b[["pred_return_q10", "pred_return_q50", "pred_return_q90"]],
        atol=1e-12,
    )


def test_load_ablation_toml_config() -> None:
    cfg = load_ablation_config(Path("configs/ablation_v1.toml"))
    assert cfg.ablation_id == "ablation_v1"
    assert cfg.prompt_version == "extraction_v1"
    assert "fed_fomc_curated" in cfg.allowed_third_party_sources
