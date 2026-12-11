"""Pruebas unitarias y anti-filtración para ingesta exógena BCCh y features condicionales."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from radar_dolar.features import (
    ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS,
    MIN_CONDITIONAL_HISTORY_OBS,
    build_causal_exogenous_feature_matrix,
    build_conditional_horizon_dataset,
    build_single_scenario_feature_vector,
    log_return_to_pct_change,
    pct_change_to_log_return,
)
from radar_dolar.ingestion import (
    DEFAULT_GLOBAL_USD_WEIGHTS,
    align_exogenous_panel,
    compute_global_usd_g6_index,
)


def _make_parity_frames(n: int = 120, seed: int = 11) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n).date
    base_levels = {
        "EUR": 0.91,
        "JPY": 145.0,
        "GBP": 0.79,
        "CAD": 1.35,
        "SEK": 10.4,
        "CHF": 0.87,
    }
    frames: dict[str, pd.DataFrame] = {}
    for cur, level in base_levels.items():
        vals = level * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=n)))
        frames[cur] = pd.DataFrame({"observation_date": dates, "value": vals})
    return frames


def _make_panel(n: int = 130, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n).date
    cu_ret = rng.normal(0.0, 0.012, size=n)
    usdg_ret = -0.3 * cu_ret + rng.normal(0.0, 0.005, size=n)
    clp_ret = -0.35 * cu_ret + 0.55 * usdg_ret + rng.normal(0.0, 0.006, size=n)
    return pd.DataFrame(
        {
            "observation_date": dates,
            "usd_clp": 950.0 * np.exp(np.cumsum(clp_ret)),
            "copper_usd_lb": 4.20 * np.exp(np.cumsum(cu_ret)),
            "global_usd_index": 100.0 * np.exp(np.cumsum(usdg_ret)),
            "copper_obs_date": dates,
            "global_usd_obs_date": dates,
            "copper_lag_days": 0,
            "global_usd_lag_days": 0,
            "copper_is_ffilled": False,
            "global_usd_is_ffilled": False,
            "series_id": "F073.TCO.PRE.Z.D",
            "version": "v_test",
        }
    )


def test_global_usd_g6_index_exact_geometric_return_and_no_backfill() -> None:
    frames = _make_parity_frames(40)
    # Quitar una observación intermedia de JPY para verificar forward-fill estrictamente causal
    frames["JPY"] = frames["JPY"].drop(index=10).reset_index(drop=True)

    idx_df = compute_global_usd_g6_index(frames, weights=DEFAULT_GLOBAL_USD_WEIGHTS)
    assert len(idx_df) == 40
    assert math.isclose(float(idx_df["value"].iloc[0]), 100.0, rel_tol=1e-12)
    assert int(idx_df["n_imputed_components"].iloc[10]) == 1

    # Verificar relación log-lineal exacta entre t=0 y t=5 (sin días imputados)
    expected_log = sum(
        w * math.log(float(frames[cur]["value"].iloc[5]) / float(frames[cur]["value"].iloc[0]))
        for cur, w in DEFAULT_GLOBAL_USD_WEIGHTS.items()
    )
    actual_log = math.log(float(idx_df["value"].iloc[5]) / float(idx_df["value"].iloc[0]))
    assert math.isclose(actual_log, expected_log, rel_tol=1e-10)


def test_align_exogenous_panel_strictly_backward_causal() -> None:
    dates = pd.bdate_range("2024-05-01", periods=10).date
    tco = pd.DataFrame({"observation_date": dates, "value": [950.0 + i for i in range(10)]})
    # Cobre falta en la posición 4 -> debe tomar el valor de posición 3 (nunca posición 5)
    cu = pd.DataFrame(
        {
            "observation_date": [d for i, d in enumerate(dates) if i != 4],
            "value": [4.0 + 0.1 * i for i in range(10) if i != 4],
        }
    )
    usdg = pd.DataFrame({"observation_date": dates, "value": [100.0 + 0.5 * i for i in range(10)]})

    panel, stats = align_exogenous_panel(tco, cu, usdg)
    assert len(panel) == 10
    assert bool(panel["copper_is_ffilled"].iloc[4]) is True
    assert panel["copper_obs_date"].iloc[4] == dates[3]
    assert math.isclose(float(panel["copper_usd_lb"].iloc[4]), 4.3, rel_tol=1e-12)
    assert stats["copper_exact_match_pct"] == pytest.approx(90.0)
    assert stats["global_usd_exact_match_pct"] == pytest.approx(100.0)


def test_causal_exogenous_features_have_zero_future_leakage() -> None:
    base_panel = _make_panel(130)
    perturbed = base_panel.copy()
    cutoff = 90
    perturbed.loc[cutoff + 1 :, "usd_clp"] *= 1.8
    perturbed.loc[cutoff + 1 :, "copper_usd_lb"] *= 0.4
    perturbed.loc[cutoff + 1 :, "global_usd_index"] *= 1.5

    f_base = build_causal_exogenous_feature_matrix(base_panel)
    f_pert = build_causal_exogenous_feature_matrix(perturbed)

    pd.testing.assert_frame_equal(
        f_base.iloc[: cutoff + 1][list(ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS)],
        f_pert.iloc[: cutoff + 1][list(ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS)],
        check_exact=False,
        atol=1e-12,
    )
    tail = f_base.iloc[MIN_CONDITIONAL_HISTORY_OBS:][list(ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS)]
    assert np.all(np.isfinite(tail.to_numpy(dtype=float)))


def test_conditional_horizon_dataset_and_pct_conversions() -> None:
    panel = _make_panel(90)
    feats = build_causal_exogenous_feature_matrix(panel)
    h_df = build_conditional_horizon_dataset(feats, horizon_obs=5)

    assert len(h_df) == 85
    expected_ret = math.log(float(panel["usd_clp"].iloc[5]) / float(panel["usd_clp"].iloc[0]))
    assert math.isclose(float(h_df["actual_return"].iloc[0]), expected_ret, rel_tol=1e-12)
    assert h_df["cutoff_date"].iloc[0] == date(2024, 1, 2)
    assert h_df["target_date"].iloc[0] == panel["observation_date"].iloc[5]

    assert math.isclose(
        log_return_to_pct_change(pct_change_to_log_return(-7.5)), -7.5, abs_tol=1e-9
    )
    with pytest.raises(ValueError, match="-100%"):
        pct_change_to_log_return(-100.0)

    state = {col: float(feats[col].iloc[-1]) for col in ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS}
    vec = build_single_scenario_feature_vector(
        state,
        copper_return=-0.05,
        global_usd_return=0.02,
        feature_columns=(
            "scenario_copper_return",
            "scenario_global_usd_return",
            "ewma_vol_lambda94",
        ),
    )
    assert vec.shape == (1, 3)
    assert math.isclose(float(vec[0, 0]), -0.05)
