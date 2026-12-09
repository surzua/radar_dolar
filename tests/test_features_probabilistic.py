"""Pruebas unitarias y anti-filtración de variables causales (Etapa 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from radar_dolar.features import (
    ACTIVE_FEATURE_COLUMNS,
    MIN_FEATURE_HISTORY_OBS,
    build_causal_feature_matrix,
    feature_catalog_to_dataframe,
)


def _sample_series(n: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n).date
    returns = rng.normal(loc=0.0, scale=0.008, size=n)
    prices = 900.0 * np.exp(np.cumsum(returns))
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


def test_causal_features_have_zero_future_leakage() -> None:
    base_df = _sample_series(130)
    perturbed_df = base_df.copy()
    cutoff_idx = 90
    # Alterar drásticamente todos los precios estrictamente posteriores al corte t
    perturbed_df.loc[cutoff_idx + 1 :, "value"] *= 2.5

    base_feats = build_causal_feature_matrix(base_df)
    pert_feats = build_causal_feature_matrix(perturbed_df)

    pd.testing.assert_frame_equal(
        base_feats.iloc[: cutoff_idx + 1][list(ACTIVE_FEATURE_COLUMNS)],
        pert_feats.iloc[: cutoff_idx + 1][list(ACTIVE_FEATURE_COLUMNS)],
        check_exact=False,
        atol=1e-12,
    )


def test_causal_features_finite_after_warmup() -> None:
    df = _sample_series(120)
    feats = build_causal_feature_matrix(df)

    valid_tail = feats.iloc[MIN_FEATURE_HISTORY_OBS:][list(ACTIVE_FEATURE_COLUMNS)]
    assert np.all(np.isfinite(valid_tail.to_numpy(dtype=float)))
    assert (valid_tail["pos_in_range_20d"] >= -1e-9).all()
    assert (valid_tail["pos_in_range_20d"] <= 1.0 + 1e-9).all()


def test_causal_features_reject_empty_or_non_positive_prices() -> None:
    with pytest.raises(ValueError, match="vacía"):
        build_causal_feature_matrix(pd.DataFrame(columns=["observation_date", "value"]))

    bad_df = _sample_series(10)
    bad_df.loc[3, "value"] = -5.0
    with pytest.raises(ValueError, match="positivos"):
        build_causal_feature_matrix(bad_df)


def test_feature_catalog_declares_active_planned_and_revisable_exclusion() -> None:
    catalog = feature_catalog_to_dataframe()
    assert set(ACTIVE_FEATURE_COLUMNS).issubset(set(catalog["name"]))
    assert "active" in set(catalog["status"])
    assert "planned_pending_verification" in set(catalog["status"])
    assert "excluded_no_vintages" in set(catalog["status"])
    assert not catalog["source"].isna().any()
    assert not catalog["availability_rule"].isna().any()
