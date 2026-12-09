"""Pruebas unitarias para los modelos benchmark de Etapa 2."""

from __future__ import annotations

import math

import numpy as np
import pytest

from radar_dolar.forecasts import (
    NaiveZeroReturnBenchmark,
    RollingMedianEmpiricalBenchmark,
    enforce_monotonic_quantiles,
)


def test_naive_zero_return_predicts_unchanged_price_with_empirical_bands() -> None:
    rng = np.random.default_rng(42)
    returns = rng.normal(loc=0.002, scale=0.01, size=300)

    model = NaiveZeroReturnBenchmark(rolling_window_obs=252)
    fc = model.predict(reference_price_clp=1000.0, past_matured_returns=returns)

    assert fc.pred_return_q50 == 0.0
    assert fc.pred_price_q50 == pytest.approx(1000.0)
    assert fc.pred_return_q10 <= fc.pred_return_q50 <= fc.pred_return_q90
    assert fc.pred_price_q10 == pytest.approx(1000.0 * math.exp(fc.pred_return_q10))
    assert fc.pred_price_q90 == pytest.approx(1000.0 * math.exp(fc.pred_return_q90))


def test_rolling_median_uses_only_tail_window() -> None:
    old_returns = np.full(100, -0.10)
    recent_returns = np.linspace(-0.02, 0.04, 50)
    all_returns = np.concatenate([old_returns, recent_returns])

    model = RollingMedianEmpiricalBenchmark(rolling_window_obs=50)
    fc = model.predict(reference_price_clp=950.0, past_matured_returns=all_returns)

    expected_q10, expected_q50, expected_q90 = np.quantile(recent_returns, [0.10, 0.50, 0.90])
    assert fc.pred_return_q10 == pytest.approx(expected_q10)
    assert fc.pred_return_q50 == pytest.approx(expected_q50)
    assert fc.pred_return_q90 == pytest.approx(expected_q90)
    assert fc.pred_price_q50 == pytest.approx(950.0 * math.exp(expected_q50))


def test_enforce_monotonic_quantiles_fixes_crossing() -> None:
    assert enforce_monotonic_quantiles(0.05, 0.01, -0.02) == (-0.02, 0.01, 0.05)


def test_models_reject_empty_or_invalid_inputs() -> None:
    model = NaiveZeroReturnBenchmark()
    with pytest.raises(ValueError, match="al menos un retorno"):
        model.predict(reference_price_clp=1000.0, past_matured_returns=np.array([]))
    with pytest.raises(ValueError, match="reference_price_clp"):
        model.predict(reference_price_clp=-10.0, past_matured_returns=np.array([0.01]))
