"""Pruebas unitarias de GARCH(1,1)-t, LightGBM cuantílico, clasificadores y calibración."""

from __future__ import annotations

import math

import numpy as np
import pytest

from radar_dolar.evaluation import (
    compute_binary_classification_metrics,
    compute_brier_score,
    compute_calibration_curve_frame,
    compute_ece,
)
from radar_dolar.forecasts import (
    EmpiricalShockRateBaseline,
    GarchVolatilityModel,
    LightGBMQuantileConfig,
    LightGBMQuantileModel,
    LightGBMShockClassifier,
    LogisticShockClassifier,
    ShockClassifierConfig,
    StudentTDistribution,
    detect_and_correct_quantile_crossing,
    fit_garch11_parameters,
    select_alert_threshold_on_dev,
)


def test_detect_and_correct_quantile_crossing_tracks_and_fixes_inversions() -> None:
    q10, q50, q90, crossed = detect_and_correct_quantile_crossing(0.02, -0.01, 0.01)
    assert crossed is True
    assert q10 <= q50 <= q90
    assert (q10, q50, q90) == (-0.01, 0.01, 0.02)

    q10_ok, q50_ok, q90_ok, crossed_ok = detect_and_correct_quantile_crossing(-0.02, 0.0, 0.03)
    assert crossed_ok is False
    assert (q10_ok, q50_ok, q90_ok) == (-0.02, 0.0, 0.03)


def test_student_t_distribution_probabilities_are_monotone_and_bounded() -> None:
    dist = StudentTDistribution(df=8.0, loc=0.0, scale=0.015, horizon_obs=5)
    p_low = dist.prob_exceed_price(950.0, 1000.0)
    p_mid = dist.prob_exceed_price(1000.0, 1000.0)
    p_high = dist.prob_exceed_price(1050.0, 1000.0)

    assert 0.0 < p_high < p_mid < p_low < 1.0
    assert math.isclose(p_mid, 0.5, abs_tol=1e-6)
    assert math.isclose(p_high + dist.prob_below_price(1050.0, 1000.0), 1.0, abs_tol=1e-9)

    p_abs_small = dist.prob_abs_return_exceed(0.01)
    p_abs_large = dist.prob_abs_return_exceed(0.05)
    assert 0.0 <= p_abs_large < p_abs_small <= 1.0


def test_garch_volatility_model_fits_and_scales_with_horizon() -> None:
    rng = np.random.default_rng(123)
    # Simular serie con clustering de volatilidad
    n = 400
    r = np.zeros(n)
    sig2 = np.full(n, 0.008**2)
    for t in range(1, n):
        sig2[t] = 2e-6 + 0.08 * (r[t - 1] ** 2) + 0.88 * sig2[t - 1]
        r[t] = rng.normal(0.0, math.sqrt(sig2[t]))

    params = fit_garch11_parameters(r)
    assert params.alpha + params.beta < 1.001
    assert params.df >= 4.5

    model = GarchVolatilityModel().fit(r)
    fc1 = model.predict(reference_price_clp=1000.0, daily_log_returns_up_to_t=r, horizon_obs=1)
    fc20 = model.predict(reference_price_clp=1000.0, daily_log_returns_up_to_t=r, horizon_obs=20)

    assert fc1.pred_return_q10 < fc1.pred_return_q50 < fc1.pred_return_q90
    assert (fc20.pred_price_q90 - fc20.pred_price_q10) > (fc1.pred_price_q90 - fc1.pred_price_q10)
    assert fc1.dist_family == "student_t"
    assert fc1.crossing_detected is False


def test_garch_fallback_on_short_series() -> None:
    short = np.array([0.005, -0.004, 0.003, -0.002, 0.006])
    params = fit_garch11_parameters(short)
    assert params.fit_method == "ewma_fallback"


def test_lgbm_quantile_model_fits_predicts_and_reports_importances() -> None:
    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(160, 5))
    y_train = 0.01 * x_train[:, 0] + rng.normal(scale=0.012, size=160)
    names = ("f0", "f1", "f2", "f3", "f4")

    cfg = LightGBMQuantileConfig(n_estimators=25, min_child_samples=15, random_state=42)
    model = LightGBMQuantileModel(config=cfg).fit(x_train, y_train, feature_names=names)

    preds = model.predict_batch(x_train[:5], np.full(5, 950.0))
    assert len(preds) == 5
    for fc in preds:
        assert fc.pred_return_q10 <= fc.pred_return_q50 <= fc.pred_return_q90
        assert fc.pred_price_q10 <= fc.pred_price_q50 <= fc.pred_price_q90

    imp = model.feature_importances_normalized()
    assert set(imp.keys()) == set(names)
    assert math.isclose(sum(imp.values()), 1.0, abs_tol=1e-6)


def test_shock_classifiers_and_calibration_metrics() -> None:
    rng = np.random.default_rng(99)
    n = 260
    x = rng.normal(size=(n, 4))
    logits = 1.4 * np.abs(x[:, 0]) - 1.6
    probs_true = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs_true).astype(int)

    emp = EmpiricalShockRateBaseline(rolling_window_obs=120).fit(x[:200], y[:200])
    log_clf = LogisticShockClassifier(random_state=42).fit(x[:200], y[:200])
    lgbm_clf = LightGBMShockClassifier(
        horizon_obs=5,
        config=ShockClassifierConfig(n_estimators=25, min_child_samples=15, random_state=42),
    ).fit(x[:200], y[:200])

    p_emp = emp.predict_proba(x[200:])
    p_log = log_clf.predict_proba(x[200:])
    p_lgbm = lgbm_clf.predict_proba(x[200:])

    for arr in (p_emp, p_log, p_lgbm):
        assert arr.shape == (60,)
        assert np.all((arr > 0.0) & (arr < 1.0))

    th_dev = select_alert_threshold_on_dev(y[:200], lgbm_clf.predict_proba(x[:200]))
    assert 0.10 <= th_dev <= 0.80

    brier_emp = compute_brier_score(y[200:], p_emp)
    metrics = compute_binary_classification_metrics(
        y[200:],
        p_lgbm,
        decision_threshold=th_dev,
        baseline_brier=brier_emp,
    )
    assert metrics["n_obs"] == 60
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0

    cal_df = compute_calibration_curve_frame(y[200:], p_lgbm, n_bins=5)
    assert not cal_df.empty
    ece = compute_ece(cal_df)
    assert 0.0 <= ece <= 1.0

    with pytest.raises(ValueError, match="misma forma"):
        compute_brier_score(np.array([0, 1]), np.array([0.5]))
