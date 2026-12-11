"""Smoke tests deterministas de las páginas Streamlit (Etapas 0 a 7)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from radar_dolar.evaluation import (
    RETROSPECTIVE_KNOWLEDGE_WARNING,
    AblationConfig,
    ForecastConfig,
    ScenariosConfig,
    TournamentConfig,
    run_ablation_experiment,
    run_benchmark_backtest,
    run_conditional_scenario_backtest,
    run_probabilistic_backtest,
)
from radar_dolar.forecasts import LightGBMQuantileConfig, ShockClassifierConfig
from radar_dolar.ingestion import FetchOutcome
from radar_dolar.news import (
    LocalRuleBaselineExtractor,
    compute_extraction_audit_metrics,
    events_to_dataframe,
    extractions_to_dataframe,
    load_curated_events,
    load_human_audit_annotations,
    load_prompt_template,
    run_extraction_batch,
)
from radar_dolar.pipelines import (
    AblationArtifacts,
    AblationLoadOutcome,
    EventsLoadOutcome,
    ForecastArtifacts,
    ForecastLoadOutcome,
    HistoryLoadOutcome,
    ScenarioArtifacts,
    ScenariosLoadOutcome,
    TournamentLoadOutcome,
)
from radar_dolar.scenarios import LinearQuantileConfig, SupportConfig

ROOT_DIR = Path(__file__).resolve().parents[1]
HOME_PATH = ROOT_DIR / "app" / "Home.py"
HISTORIA_PATH = ROOT_DIR / "app" / "pages" / "1_Historia.py"
TORNEO_PATH = ROOT_DIR / "app" / "pages" / "2_Torneo.py"
PRONOSTICO_PATH = ROOT_DIR / "app" / "pages" / "3_Pronostico.py"
EVENTOS_PATH = ROOT_DIR / "app" / "pages" / "4_Eventos.py"
NOTICIAS_LLM_PATH = ROOT_DIR / "app" / "pages" / "5_Noticias_LLM.py"
ESCENARIOS_PATH = ROOT_DIR / "app" / "pages" / "6_Escenarios.py"
ESTADO_COMUNIDAD_PATH = ROOT_DIR / "app" / "pages" / "7_Estado_y_Comunidad.py"


def test_home_app_renders_cleanly_in_manual_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "radar_dolar.ingestion.get_latest_usd_clp_with_fallback",
        lambda **_: FetchOutcome(
            observation=None,
            mode="manual_only",
            message="Modo manual para prueba determinista.",
        ),
    )

    at = AppTest.from_file(str(HOME_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Radar de shocks USD/CLP" in at.title[0].value

    markdown_text = "\n".join(block.value for block in at.markdown)
    assert "F073.TCO.PRE.Z.D" in markdown_text
    lower_text = markdown_text.lower()
    assert "no pronósticos" in lower_text or "no son pronósticos" in lower_text
    assert len(at.dataframe) >= 1


def test_home_app_recomputes_when_amount_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "radar_dolar.ingestion.get_latest_usd_clp_with_fallback",
        lambda **_: FetchOutcome(
            observation=None,
            mode="manual_only",
            message="Modo manual para prueba determinista.",
        ),
    )

    at = AppTest.from_file(str(HOME_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    at.number_input[0].set_value(2000.0).run()

    assert not at.exception
    metric_values = [metric.value for metric in at.metric]
    assert "USD 2.000,00" in metric_values


def test_historia_page_renders_metrics_episodes_and_export(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_df = pd.DataFrame(
        [
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 1),
                "value": 980.0,
                "unit": "CLP/USD",
                "source": "Banco Central de Chile (BCCh) — Dólar observado",
                "available_at": "2026-12-01T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v20261208T210000Z",
            },
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 4),
                "value": 1030.0,
                "unit": "CLP/USD",
                "source": "Banco Central de Chile (BCCh) — Dólar observado",
                "available_at": "2026-12-04T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v20261208T210000Z",
            },
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 7),
                "value": 1035.9,
                "unit": "CLP/USD",
                "source": "Banco Central de Chile (BCCh) — Dólar observado",
                "available_at": "2026-12-07T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v20261208T210000Z",
            },
        ]
    )
    sample_meta = {
        "series_id": "F073.TCO.PRE.Z.D",
        "min_date": "2026-12-01",
        "max_date": "2026-12-07",
        "total_observations": 3,
        "retrieved_at_santiago": "2026-12-08T20:57:00-03:00",
        "version": "v20261208T210000Z",
        "validation": {"valid_rows": 3, "quarantined_rows": 0, "duplicate_dates_removed": 0},
    }
    monkeypatch.setattr(
        "radar_dolar.pipelines.get_usd_clp_history_with_fallback",
        lambda **_: HistoryLoadOutcome(
            df=sample_df,
            metadata=sample_meta,
            mode="live",
            message="Serie de prueba determinista.",
        ),
    )

    at = AppTest.from_file(str(HISTORIA_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Radar histórico USD/CLP" in at.title[0].value
    assert len(at.metric) >= 4
    assert len(at.dataframe) >= 2


def test_torneo_page_renders_metrics_and_curves(monkeypatch: pytest.MonkeyPatch) -> None:
    dates = pd.bdate_range("2024-07-01", periods=120).date
    prices = [950.0 + (idx * 0.4) + ((idx % 5) - 2) * 3.0 for idx in range(len(dates))]
    df = pd.DataFrame(
        {
            "series_id": "F073.TCO.PRE.Z.D",
            "observation_date": dates,
            "value": prices,
            "unit": "CLP/USD",
            "source": "BCCh",
            "version": "v_smoke",
        }
    )
    cfg = TournamentConfig(
        horizons_obs=(1, 5),
        rolling_window_obs=25,
        min_warmup_obs=25,
        development_end_date=dates[80],
    )
    result = run_benchmark_backtest(df, config=cfg, data_version="v_smoke")
    manifest = {
        "tournament_id": cfg.tournament_id,
        "data_version": "v_smoke",
        "generated_at_santiago": "2026-12-08T21:15:00-03:00",
        "config": cfg.to_dict(),
        "embargo_counts": {str(k): v for k, v in result.embargo_counts.items()},
        "matured_predictions": int(result.predictions_df["is_matured"].sum()),
    }

    monkeypatch.setattr(
        "radar_dolar.pipelines.get_tournament_with_fallback",
        lambda **_: TournamentLoadOutcome(
            predictions_df=result.predictions_df,
            metrics_overall_df=result.metrics_overall_df,
            metrics_by_year_df=result.metrics_by_year_df,
            manifest=manifest,
            mode="live",
            message="Torneo determinista de prueba.",
        ),
    )

    at = AppTest.from_file(str(TORNEO_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Torneo retrospectivo de benchmarks" in at.title[0].value
    assert len(at.dataframe) >= 1


def test_pronostico_page_renders_forecasts_thresholds_and_alerts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2024-01-02", periods=220).date
    prices = 950.0 * np.exp(np.cumsum(rng.normal(0.0, 0.011, size=len(dates))))
    df = pd.DataFrame(
        {
            "series_id": "F073.TCO.PRE.Z.D",
            "observation_date": dates,
            "value": prices,
            "unit": "CLP/USD",
            "source": "BCCh",
            "version": "v_smoke_e3",
        }
    )
    cfg = ForecastConfig(
        forecast_id="forecast_smoke",
        horizons_obs=(1, 5),
        rolling_window_obs=60,
        min_warmup_obs=60,
        refit_step_obs=30,
        development_end_date=dates[165],
        shock_horizon_obs=5,
        shock_threshold_return=0.018,
        lgbm_config=LightGBMQuantileConfig(n_estimators=20, min_child_samples=15, random_state=42),
        shock_config=ShockClassifierConfig(n_estimators=20, min_child_samples=15, random_state=42),
    )
    result = run_probabilistic_backtest(df, config=cfg, data_version="v_smoke_e3")
    manifest = {
        "forecast_id": cfg.forecast_id,
        "data_version": "v_smoke_e3",
        "generated_at_santiago": "2026-12-08T21:30:00-03:00",
        "timezone": "America/Santiago",
        "latest_cutoff_date": str(result.latest_forecasts_df["cutoff_date"].iloc[0]),
        "latest_reference_price_clp": float(
            result.latest_forecasts_df["reference_price_clp"].iloc[0]
        ),
        "config": cfg.to_dict(),
        "embargo_counts": {str(k): v for k, v in result.embargo_counts.items()},
        "crossing_summary": result.crossing_summary,
        "shock_decision_thresholds_dev": result.shock_decision_thresholds,
        "matured_predictions": int(result.predictions_df["is_matured"].sum()),
    }
    artifacts = ForecastArtifacts(
        predictions_df=result.predictions_df,
        metrics_overall_df=result.metrics_overall_df,
        metrics_by_year_df=result.metrics_by_year_df,
        latest_forecasts_df=result.latest_forecasts_df,
        shock_predictions_df=result.shock_predictions_df,
        shock_metrics_df=result.shock_metrics_df,
        shock_calibration_df=result.shock_calibration_df,
        distribution_calibration_df=result.distribution_calibration_df,
        feature_importance_df=result.feature_importance_df,
        benchmark_comparison_df=result.benchmark_comparison_df,
        manifest=manifest,
    )

    monkeypatch.setattr(
        "radar_dolar.ops.health.current_santiago_date",
        lambda _tz="America/Santiago": dates[-1],
    )
    monkeypatch.setattr(
        "radar_dolar.pipelines.get_forecasts_with_fallback",
        lambda **_: ForecastLoadOutcome(
            artifacts=artifacts,
            mode="precomputed",
            message="Artefactos deterministas de prueba.",
        ),
    )

    at = AppTest.from_file(str(PRONOSTICO_PATH), default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Pronóstico probabilístico y alertas USD/CLP" in at.title[0].value
    assert len(at.metric) >= 7
    assert len(at.dataframe) >= 4


def test_pronostico_page_disables_operational_forecasts_when_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(19)
    dates = pd.bdate_range("2024-01-02", periods=220).date
    prices = 950.0 * np.exp(np.cumsum(rng.normal(0.0, 0.011, size=len(dates))))
    df = pd.DataFrame(
        {
            "series_id": "F073.TCO.PRE.Z.D",
            "observation_date": dates,
            "value": prices,
            "unit": "CLP/USD",
            "source": "BCCh",
            "version": "v_stale_e7",
        }
    )
    cfg = ForecastConfig(
        forecast_id="forecast_stale",
        horizons_obs=(1, 5),
        rolling_window_obs=60,
        min_warmup_obs=60,
        refit_step_obs=30,
        development_end_date=dates[165],
        shock_horizon_obs=5,
        shock_threshold_return=0.018,
        lgbm_config=LightGBMQuantileConfig(n_estimators=20, min_child_samples=15, random_state=42),
        shock_config=ShockClassifierConfig(n_estimators=20, min_child_samples=15, random_state=42),
    )
    result = run_probabilistic_backtest(df, config=cfg, data_version="v_stale_e7")
    manifest = {
        "forecast_id": cfg.forecast_id,
        "data_version": "v_stale_e7",
        "generated_at_santiago": "2024-11-05T21:30:00-03:00",
        "timezone": "America/Santiago",
        "latest_cutoff_date": str(result.latest_forecasts_df["cutoff_date"].iloc[0]),
        "latest_reference_price_clp": float(
            result.latest_forecasts_df["reference_price_clp"].iloc[0]
        ),
        "config": cfg.to_dict(),
        "embargo_counts": {str(k): v for k, v in result.embargo_counts.items()},
        "crossing_summary": result.crossing_summary,
        "shock_decision_thresholds_dev": result.shock_decision_thresholds,
        "matured_predictions": int(result.predictions_df["is_matured"].sum()),
    }
    artifacts = ForecastArtifacts(
        predictions_df=result.predictions_df,
        metrics_overall_df=result.metrics_overall_df,
        metrics_by_year_df=result.metrics_by_year_df,
        latest_forecasts_df=result.latest_forecasts_df,
        shock_predictions_df=result.shock_predictions_df,
        shock_metrics_df=result.shock_metrics_df,
        shock_calibration_df=result.shock_calibration_df,
        distribution_calibration_df=result.distribution_calibration_df,
        feature_importance_df=result.feature_importance_df,
        benchmark_comparison_df=result.benchmark_comparison_df,
        manifest=manifest,
    )

    # Fecha actual mucho posterior al último corte -> debe desactivar bloques operativos
    monkeypatch.setattr(
        "radar_dolar.ops.health.current_santiago_date",
        lambda _tz="America/Santiago": date(2026, 12, 10),
    )
    monkeypatch.setattr(
        "radar_dolar.pipelines.get_forecasts_with_fallback",
        lambda **_: ForecastLoadOutcome(
            artifacts=artifacts,
            mode="precomputed",
            message="Artefactos vencidos para prueba de degradación.",
        ),
    )

    at = AppTest.from_file(str(PRONOSTICO_PATH), default_timeout=20)
    at.run()

    assert not at.exception
    error_texts = "\n".join(err.value for err in at.error)
    warning_texts = "\n".join(warn.value for warn in at.warning)
    assert "Pronósticos operativos desactivados" in error_texts
    assert "Bloque operativo desactivado por política de frescura" in warning_texts
    # El backtest histórico y la calibración siguen visibles
    assert len(at.dataframe) >= 2


def test_eventos_page_renders_timeline_inspector_and_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dates = pd.bdate_range("2024-01-02", periods=260).date
    prices = [930.0 + (idx % 15) * 2.5 for idx in range(len(dates))]
    history_df = pd.DataFrame(
        {
            "series_id": "F073.TCO.PRE.Z.D",
            "observation_date": dates,
            "value": prices,
            "unit": "CLP/USD",
            "source": "BCCh",
            "version": "v_smoke_e4",
        }
    )
    curated, _ = load_curated_events(ROOT_DIR / "data" / "events" / "curated_events.jsonl")
    events_df = events_to_dataframe(curated)

    monkeypatch.setattr(
        "radar_dolar.pipelines.get_usd_clp_history_with_fallback",
        lambda **_: HistoryLoadOutcome(
            df=history_df,
            metadata={"version": "v_smoke_e4"},
            mode="live",
            message="Serie de prueba.",
        ),
    )
    monkeypatch.setattr(
        "radar_dolar.pipelines.get_events_with_fallback",
        lambda **_: EventsLoadOutcome(
            df=events_df,
            metadata={
                "corpus_id": "events_v1",
                "total_events": len(events_df),
                "captured_at_santiago": "2026-12-08T22:15:00-03:00",
                "by_precision": {
                    "exact": int((events_df["timestamp_precision"] == "exact").sum()),
                    "date_only_conservative": int(
                        (events_df["timestamp_precision"] == "date_only_conservative").sum()
                    ),
                },
            },
            mode="curated_only_fallback",
            message="Corpus curado determinista de prueba.",
        ),
    )

    at = AppTest.from_file(str(EVENTOS_PATH), default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Cronología de eventos" in at.title[0].value
    assert len(at.metric) >= 9
    assert len(at.dataframe) >= 1


def test_noticias_llm_page_renders_ablation_audit_and_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(55)
    dates = pd.bdate_range("2024-01-02", periods=220).date
    prices = 940.0 * np.exp(np.cumsum(rng.normal(0.0, 0.011, size=len(dates))))
    series_df = pd.DataFrame(
        {
            "series_id": "F073.TCO.PRE.Z.D",
            "observation_date": dates,
            "value": prices,
            "unit": "CLP/USD",
            "source": "BCCh",
            "version": "v_smoke_e5",
        }
    )

    curated, _ = load_curated_events(ROOT_DIR / "data" / "events" / "curated_events.jsonl")
    events_df = events_to_dataframe(curated)
    prompt_text, prompt_sha = load_prompt_template(ROOT_DIR / "configs/prompts/extraction_v1.md")
    batch = run_extraction_batch(
        events_df,
        extractor=LocalRuleBaselineExtractor(),
        prompt_text=prompt_text,
        prompt_version="extraction_v1",
        prompt_sha256=prompt_sha,
    )
    ext_df = extractions_to_dataframe(batch.records).merge(
        events_df[["event_id", "available_cutoff_date"]],
        on="event_id",
        how="left",
    )
    annotations = load_human_audit_annotations(ROOT_DIR / "data/events/audit_sample_v1.jsonl")
    audit = compute_extraction_audit_metrics(ext_df, annotations)

    cfg = AblationConfig(
        ablation_id="ablation_smoke",
        horizons_obs=(1, 5),
        rolling_window_obs=60,
        min_warmup_obs=60,
        refit_step_obs=35,
        development_end_date=dates[165],
        shock_horizon_obs=5,
        shock_threshold_return=0.018,
        bootstrap_replicates=80,
        lgbm_config=LightGBMQuantileConfig(n_estimators=20, min_child_samples=15, random_state=42),
        shock_config=ShockClassifierConfig(n_estimators=20, min_child_samples=15, random_state=42),
    )
    ab_res = run_ablation_experiment(series_df, ext_df, config=cfg, data_version="v_smoke_e5")
    manifest = {
        "ablation_id": cfg.ablation_id,
        "latest_series_date": str(dates[-1]),
        "retrospective_warning": RETROSPECTIVE_KNOWLEDGE_WARNING,
        "extraction": {
            "backend_name": batch.backend_name,
            "model_version": batch.model_version,
            "prompt_version": batch.prompt_version,
            "prompt_sha256": batch.prompt_sha256[:16],
            "total_attempted": batch.total_attempted,
            "succeeded": batch.succeeded,
            "failed": 0,
            "skipped_license": 0,
            "extraction_rate_pct": batch.extraction_rate_pct,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
        },
        "audit": {
            "n_audited": audit.n_audited,
            "topic_agreement_pct": audit.topic_agreement_pct,
            "topic_cohens_kappa": audit.topic_cohens_kappa,
            "direction_agreement_pct": audit.direction_agreement_pct,
            "direction_cohens_kappa": audit.direction_cohens_kappa,
            "date_accuracy_pct": audit.date_accuracy_pct,
            "ambiguous_cases_count": audit.ambiguous_cases_count,
        },
        "prospective_ledger": {
            "ledger_path": "artifacts/prospective_ledger/frozen_extractions.jsonl",
            "newly_frozen_count": len(ext_df),
            "total_frozen_entries": len(ext_df),
        },
    }
    artifacts = AblationArtifacts(
        extractions_df=ext_df,
        metrics_overall_df=ab_res.metrics_overall_df,
        ablation_comparison_df=ab_res.ablation_comparison_df,
        shock_metrics_df=ab_res.shock_metrics_df,
        shock_comparison_df=ab_res.shock_comparison_df,
        audit_detail_df=audit.audit_detail_df,
        audit_confidence_df=audit.confidence_calibration_df,
        prospective_eval_df=pd.DataFrame(),
        manifest=manifest,
    )

    monkeypatch.setattr(
        "radar_dolar.pipelines.get_ablation_with_fallback",
        lambda **_: AblationLoadOutcome(
            artifacts=artifacts,
            mode="precomputed",
            message="Ablation determinista de prueba.",
        ),
    )

    at = AppTest.from_file(str(NOTICIAS_LLM_PATH), default_timeout=25)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "¿Aportan las noticias?" in at.title[0].value
    assert len(at.metric) >= 10
    assert len(at.dataframe) >= 4


def test_escenarios_page_renders_conditional_lab_and_blocks_out_of_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(77)
    dates = pd.bdate_range("2024-01-02", periods=240).date
    cu_ret = rng.normal(0.0, 0.013, size=len(dates))
    usdg_ret = -0.3 * cu_ret + rng.normal(0.0, 0.005, size=len(dates))
    clp_ret = -0.4 * cu_ret + 0.6 * usdg_ret + rng.normal(0.0, 0.005, size=len(dates))
    panel = pd.DataFrame(
        {
            "observation_date": dates,
            "usd_clp": 960.0 * np.exp(np.cumsum(clp_ret)),
            "copper_usd_lb": 4.3 * np.exp(np.cumsum(cu_ret)),
            "global_usd_index": 100.0 * np.exp(np.cumsum(usdg_ret)),
            "version": "v_smoke_e6",
        }
    )
    cfg = ScenariosConfig(
        scenarios_id="scenarios_smoke",
        horizons_obs=(1, 5),
        rolling_window_obs=60,
        min_warmup_obs=70,
        refit_step_obs=35,
        development_end_date=dates[175],
        bootstrap_replicates=60,
        support_config=SupportConfig(min_neighbors_allowed=5, high_support_neighbors=15),
        grid_points_per_axis=7,
        linear_config=LinearQuantileConfig(alpha=0.001),
        lgbm_config=LightGBMQuantileConfig(n_estimators=20, min_child_samples=15, random_state=42),
    )
    res = run_conditional_scenario_backtest(panel, config=cfg, data_version="v_smoke_e6")
    manifest = {
        "scenarios_id": cfg.scenarios_id,
        "data_version": "v_smoke_e6",
        "generated_at_santiago": "2026-12-10T21:15:00-03:00",
        "latest_cutoff_date": res.latest_state["cutoff_date"],
        "sources": {
            "usd_clp": "F073.TCO.PRE.Z.D",
            "copper": "F019.PPB.PRE.100.D",
        },
        "config": cfg.to_dict(),
    }
    artifacts = ScenarioArtifacts(
        metrics_overall_df=res.metrics_overall_df,
        metrics_by_year_df=res.metrics_by_year_df,
        model_comparison_df=res.model_comparison_df,
        historical_episodes_df=res.historical_episodes_df,
        unconditional_latest_df=res.unconditional_latest_df,
        response_surface_grid_df=res.response_surface_grid_df,
        models_payload=res.fitted_models_payload,
        manifest=manifest,
    )

    monkeypatch.setattr(
        "radar_dolar.pipelines.get_scenarios_with_fallback",
        lambda **_: ScenariosLoadOutcome(
            artifacts=artifacts,
            mode="precomputed",
            message="Artefactos deterministas de escenarios.",
        ),
    )

    at = AppTest.from_file(str(ESCENARIOS_PATH), default_timeout=25)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Laboratorio de escenarios" in at.title[0].value
    assert len(at.metric) >= 8
    assert len(at.dataframe) >= 3

    # Mover ambos sliders a un extremo fuera de soporte 2D y verificar bloqueo explícito
    cu_slider = at.slider[0]
    usdg_slider = at.slider[1]
    cu_slider.set_value(cu_slider.max)
    usdg_slider.set_value(usdg_slider.max)
    at.run()

    assert not at.exception
    error_texts = "\n".join(err.value for err in at.error)
    assert "Extrapolación bloqueada" in error_texts or "Fuera de soporte" in error_texts

    # Simular retorno multipágina: Streamlit limpia claves de widget pero conserva estado propio
    at_return = AppTest.from_file(str(ESCENARIOS_PATH), default_timeout=25)
    at_return.session_state["_scen_saved_values"] = {
        "scen_horizon": 5,
        "scen_copper_pct": -2.5,
        "scen_global_usd_pct": 1.0,
        "scen_model_id": "conditional_linear_qr",
        "scen_amount_usd": 2000.0,
    }
    at_return.run()
    assert not at_return.exception
    assert len(at_return.title) == 1
    assert at_return.slider[0].value == -2.5


def test_estado_y_comunidad_page_renders_ops_ledger_and_community() -> None:
    at = AppTest.from_file(str(ESTADO_COMUNIDAD_PATH), default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Estado operativo" in at.title[0].value
    assert len(at.tabs) == 4
    assert len(at.metric) >= 11
    assert len(at.dataframe) >= 4
    info_texts = "\n".join(block.value for block in at.info)
    assert "¿Mejoran las noticias la predicción" in info_texts
