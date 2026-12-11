"""Pruebas end-to-end del backtest condicional y persistencia atómica de Etapa 6."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from radar_dolar.evaluation import (
    ScenariosConfig,
    load_scenarios_config,
    run_conditional_scenario_backtest,
)
from radar_dolar.forecasts import LightGBMQuantileConfig
from radar_dolar.pipelines import (
    get_scenarios_with_fallback,
    load_scenario_artifacts,
    save_scenario_artifacts,
)
from radar_dolar.scenarios import LinearQuantileConfig, SupportConfig


def _sample_panel(n: int = 260, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n).date
    cu_ret = rng.normal(0.0, 0.014, size=n)
    usdg_ret = -0.3 * cu_ret + rng.normal(0.0, 0.005, size=n)
    clp_ret = -0.4 * cu_ret + 0.6 * usdg_ret + rng.normal(0.0, 0.005, size=n)
    return pd.DataFrame(
        {
            "observation_date": dates,
            "usd_clp": 950.0 * np.exp(np.cumsum(clp_ret)),
            "copper_usd_lb": 4.20 * np.exp(np.cumsum(cu_ret)),
            "global_usd_index": 100.0 * np.exp(np.cumsum(usdg_ret)),
            "version": "v_pipe_e6",
        }
    )


def test_conditional_backtest_embargo_regimes_and_artifact_roundtrip(tmp_path: Path) -> None:
    panel = _sample_panel(260)
    dev_end = panel["observation_date"].iloc[185]

    cfg = ScenariosConfig(
        scenarios_id="scenarios_test",
        horizons_obs=(1, 5),
        rolling_window_obs=60,
        min_warmup_obs=70,
        refit_step_obs=30,
        development_end_date=dev_end,
        bootstrap_replicates=60,
        support_config=SupportConfig(min_neighbors_allowed=5, high_support_neighbors=15),
        grid_points_per_axis=7,
        linear_config=LinearQuantileConfig(alpha=0.001),
        lgbm_config=LightGBMQuantileConfig(n_estimators=20, min_child_samples=15, random_state=42),
    )

    result = run_conditional_scenario_backtest(panel, config=cfg, data_version="v_pipe_e6")

    assert result.embargo_counts[1] == 0
    assert result.embargo_counts[5] == 4
    assert {"development", "holdout"}.issubset(set(result.metrics_overall_df["split"].unique()))
    assert {
        "unconditional_rw",
        "exogenous_lagged_lgbm",
        "conditional_linear_qr",
        "conditional_lgbm_qr",
    }.issubset(set(result.metrics_overall_df["model_id"].unique()))
    assert {
        "ex_ante_operational",
        "conditional_retrospective_oracle",
    } == set(result.metrics_overall_df["regime"].unique())

    # Guardar y recargar desde disco sin pickle
    art_dir = tmp_path / "scenarios_v1"
    save_scenario_artifacts(result, artifacts_dir=art_dir)
    loaded = load_scenario_artifacts(artifacts_dir=art_dir)
    assert loaded is not None
    assert loaded.available_horizons == [1, 5]
    assert loaded.get_unconditional_quantiles(5) is not None

    lin_m = loaded.get_model(5, "conditional_linear_qr")
    lgb_m = loaded.get_model(5, "conditional_lgbm_qr")
    assert lin_m.model_id == "conditional_linear_qr"
    assert lgb_m.model_id == "conditional_lgbm_qr"

    # Servir precalculado sin llamar red
    outcome = get_scenarios_with_fallback(
        config=cfg,
        artifacts_dir=art_dir,
        allow_live_retrain=False,
    )
    assert outcome.mode == "precomputed"
    assert outcome.artifacts is not None


def test_load_scenarios_config_reads_frozen_toml() -> None:
    cfg = load_scenarios_config()
    assert cfg.scenarios_id == "scenarios_v1"
    assert cfg.horizons_obs == (1, 5, 20)
    assert cfg.support_config.min_neighbors_allowed == 5
    assert sum(cfg.global_usd_weights_dict.values()) == pytest.approx(1.0)
