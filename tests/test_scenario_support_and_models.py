"""Pruebas de soporte estadístico 2D, modelos condicionales sin pickle y ficha compartible."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from radar_dolar.features import (
    LGBM_CONDITIONAL_FEATURE_COLUMNS,
    LINEAR_CONDITIONAL_FEATURE_COLUMNS,
    MIN_CONDITIONAL_HISTORY_OBS,
    build_causal_exogenous_feature_matrix,
    build_conditional_horizon_dataset,
)
from radar_dolar.forecasts import LightGBMQuantileConfig
from radar_dolar.scenarios import (
    LightGBMConditionalModel,
    LinearQuantileConditionalModel,
    LinearQuantileConfig,
    ScenarioSupportEvaluator,
    SupportConfig,
    build_response_surface_grid,
    build_scenario_card,
    compute_scenario_hash,
    parse_scenario_query_params,
    predict_single_conditional_scenario,
)


def _synthetic_panel(n: int = 360, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n).date
    cu_ret = rng.normal(0.0, 0.013, size=n)
    # Correlación negativa realista entre cobre y dólar global
    usdg_ret = -0.35 * cu_ret + rng.normal(0.0, 0.0045, size=n)
    clp_ret = -0.45 * cu_ret + 0.65 * usdg_ret + rng.normal(0.0, 0.0055, size=n)
    return pd.DataFrame(
        {
            "observation_date": dates,
            "usd_clp": 940.0 * np.exp(np.cumsum(clp_ret)),
            "copper_usd_lb": 4.10 * np.exp(np.cumsum(cu_ret)),
            "global_usd_index": 100.0 * np.exp(np.cumsum(usdg_ret)),
            "version": "v_syn",
        }
    )


def test_support_evaluator_detects_supported_low_support_and_blocks_extrapolation() -> None:
    panel = _synthetic_panel(380)
    feats = build_causal_exogenous_feature_matrix(panel)
    h_df = build_conditional_horizon_dataset(feats, horizon_obs=5)
    ep_df = h_df.iloc[MIN_CONDITIONAL_HISTORY_OBS:].reset_index(drop=True)

    evaluator = ScenarioSupportEvaluator(
        ep_df,
        config=SupportConfig(min_neighbors_allowed=5, high_support_neighbors=25),
    )

    # 1. Centro (0% / 0%) debe estar bien respaldado
    center = evaluator.evaluate(0.0, 0.0)
    assert center.status == "supported"
    assert center.is_blocked is False
    assert center.n_comparable_obs >= 25
    assert center.empirical_clp_return_q10 is not None
    assert (
        center.empirical_clp_return_q10
        <= center.empirical_clp_return_q50
        <= center.empirical_clp_return_q90
    )

    # 2. Combinación extrema fuera de soporte (ej. Cobre +35% y USD Global +18%) debe bloquearse
    extreme = evaluator.evaluate(35.0, 18.0)
    assert extreme.status == "out_of_support_blocked"
    assert extreme.is_blocked is True
    assert extreme.n_comparable_obs < 5
    assert extreme.empirical_clp_return_q50 is None

    # 3. El punto soportado más cercano debe efectivamente quedar desbloqueado
    snapped = evaluator.evaluate(
        extreme.nearest_supported_copper_pct,
        extreme.nearest_supported_global_usd_pct,
    )
    assert snapped.is_blocked is False

    # 4. Todos los presets históricos generados deben estar dentro de soporte
    presets = evaluator.build_historical_presets()
    assert len(presets) == 5
    for preset in presets:
        check = evaluator.evaluate(preset["copper_pct"], preset["global_usd_pct"])
        assert check.is_blocked is False


def test_conditional_models_json_and_text_roundtrip_exact_and_monotonic() -> None:
    panel = _synthetic_panel(320, seed=7)
    feats = build_causal_exogenous_feature_matrix(panel)
    h_df = build_conditional_horizon_dataset(feats, horizon_obs=5)
    train_df = h_df.iloc[MIN_CONDITIONAL_HISTORY_OBS:].reset_index(drop=True)

    y_tr = train_df["actual_return"].to_numpy(dtype=float)
    x_lin = train_df[list(LINEAR_CONDITIONAL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    x_lgb = train_df[list(LGBM_CONDITIONAL_FEATURE_COLUMNS)].to_numpy(dtype=float)

    lin_model = LinearQuantileConditionalModel(LinearQuantileConfig(alpha=0.0005)).fit(
        x_lin, y_tr, feature_names=LINEAR_CONDITIONAL_FEATURE_COLUMNS
    )
    lgb_model = LightGBMConditionalModel(
        LightGBMQuantileConfig(n_estimators=25, min_child_samples=15, random_state=42)
    ).fit(x_lgb, y_tr, feature_names=LGBM_CONDITIONAL_FEATURE_COLUMNS)

    # Verificar round-trip JSON puro (sin pickle)
    lin_reloaded = LinearQuantileConditionalModel.from_dict(
        json.loads(json.dumps(lin_model.to_dict()))
    )
    lgb_reloaded = LightGBMConditionalModel.from_dict(json.loads(json.dumps(lgb_model.to_dict())))

    latest_state = {
        col: float(feats[col].iloc[-1])
        for col in feats.columns
        if col not in {"observation_date", "value"}
    }
    ref_price = float(panel["usd_clp"].iloc[-1])

    fc_lin_1 = predict_single_conditional_scenario(
        lin_model,
        latest_state=latest_state,
        reference_price_clp=ref_price,
        copper_pct=-4.0,
        global_usd_pct=1.5,
    )
    fc_lin_2 = predict_single_conditional_scenario(
        lin_reloaded,
        latest_state=latest_state,
        reference_price_clp=ref_price,
        copper_pct=-4.0,
        global_usd_pct=1.5,
    )
    assert math.isclose(fc_lin_1.pred_return_q50, fc_lin_2.pred_return_q50, abs_tol=1e-12)
    assert fc_lin_1.pred_price_q10 <= fc_lin_1.pred_price_q50 <= fc_lin_1.pred_price_q90

    fc_lgb_1 = predict_single_conditional_scenario(
        lgb_model,
        latest_state=latest_state,
        reference_price_clp=ref_price,
        copper_pct=-4.0,
        global_usd_pct=1.5,
    )
    fc_lgb_2 = predict_single_conditional_scenario(
        lgb_reloaded,
        latest_state=latest_state,
        reference_price_clp=ref_price,
        copper_pct=-4.0,
        global_usd_pct=1.5,
    )
    assert math.isclose(fc_lgb_1.pred_return_q50, fc_lgb_2.pred_return_q50, abs_tol=1e-10)
    assert fc_lgb_1.pred_price_q10 <= fc_lgb_1.pred_price_q50 <= fc_lgb_1.pred_price_q90

    # Signo económico coherente en el lineal sintético (cobre sube -> CLP baja; USDG sube -> sube)
    sens = lin_model.median_sensitivities_original_scale()
    assert sens["scenario_copper_return"] < 0.0
    assert sens["scenario_global_usd_return"] > 0.0

    # Verificar que la grilla 2D enmascara con NaN los nodos bloqueados
    evaluator = ScenarioSupportEvaluator(train_df)
    grid = build_response_surface_grid(
        {lin_model.model_id: lin_model},
        support_evaluator=evaluator,
        latest_state=latest_state,
        reference_price_clp=ref_price,
        horizon_obs=5,
        grid_points_per_axis=9,
    )
    assert len(grid) == 81
    blocked_rows = grid.loc[grid["is_blocked"]]
    if not blocked_rows.empty:
        assert blocked_rows["pred_return_q50"].isna().all()


def test_shareable_card_deterministic_hash_blocking_and_query_params() -> None:
    panel = _synthetic_panel(260)
    feats = build_causal_exogenous_feature_matrix(panel)
    ep_df = build_conditional_horizon_dataset(feats, horizon_obs=5).iloc[
        MIN_CONDITIONAL_HISTORY_OBS:
    ]
    evaluator = ScenarioSupportEvaluator(ep_df)

    h1 = compute_scenario_hash(
        scenarios_id="scenarios_v1",
        data_version="v1",
        model_id="conditional_linear_qr",
        model_version="1.0.0",
        cutoff_date="2026-12-10",
        horizon_obs=5,
        copper_pct=-3.0,
        global_usd_pct=1.2,
    )
    h2 = compute_scenario_hash(
        scenarios_id="scenarios_v1",
        data_version="v1",
        model_id="conditional_linear_qr",
        model_version="1.0.0",
        cutoff_date="2026-12-10",
        horizon_obs=5,
        copper_pct=-3.0,
        global_usd_pct=1.2,
    )
    assert h1 == h2 and len(h1) == 12

    blocked_sup = evaluator.evaluate(40.0, 20.0)
    blocked_card = build_scenario_card(
        scenarios_id="scenarios_v1",
        data_version="v1",
        model_id="conditional_linear_qr",
        model_name="Lineal L1",
        model_version="1.0.0",
        model_generated_at_santiago="2026-12-10T21:00:00-03:00",
        cutoff_date="2026-12-10",
        horizon_obs=5,
        reference_price_clp=1020.0,
        reference_copper_usd_lb=5.5,
        reference_global_usd_index=105.0,
        copper_pct=40.0,
        global_usd_pct=20.0,
        support=blocked_sup,
        conditional_quantiles_return=(-0.01, 0.0, 0.01),
    )
    assert blocked_card.is_blocked is True
    assert blocked_card.cond_price_q50 is None
    assert "Bloqueado" in blocked_card.to_markdown()
    assert "no es pronóstico" in blocked_card.to_markdown().lower()

    parsed = parse_scenario_query_params(
        {"h": "20", "cu": "-5.5", "usdg": "2.4", "model": "conditional_lgbm_qr", "usd": "2500"},
        allowed_horizons=(1, 5, 20),
        allowed_models=("conditional_linear_qr", "conditional_lgbm_qr"),
    )
    assert parsed == {
        "horizon_obs": 20,
        "copper_pct": -5.5,
        "global_usd_pct": 2.4,
        "model_id": "conditional_lgbm_qr",
        "amount_usd": 2500.0,
    }
