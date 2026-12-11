"""Pruebas de política de frescura, salud operativa, bitácora y orquestador (Etapa 7)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from radar_dolar.ingestion import BCChCredentials
from radar_dolar.ops import (
    DataCorrectionRecord,
    OpsConfig,
    append_data_correction,
    collect_system_health,
    components_health_to_dataframe,
    count_business_days_between,
    evaluate_forecast_freshness,
    load_community_impact,
    load_data_corrections,
    load_health_snapshot,
    load_run_history,
    run_history_to_dataframe,
    run_ops_pipeline,
)


def test_count_business_days_between_skips_weekends() -> None:
    # Viernes 2026-12-04 -> Lunes 2026-12-07 = 1 día hábil (lunes)
    assert count_business_days_between(date(2026, 12, 4), date(2026, 12, 7)) == 1
    # Lunes 2026-12-07 -> Jueves 2026-12-10 = 3 días hábiles
    assert count_business_days_between(date(2026, 12, 7), date(2026, 12, 10)) == 3
    # Misma fecha o anterior = 0
    assert count_business_days_between(date(2026, 12, 10), date(2026, 12, 10)) == 0
    assert count_business_days_between(date(2026, 12, 11), date(2026, 12, 10)) == 0


def test_evaluate_forecast_freshness_enforces_degradation_policy() -> None:
    cfg = OpsConfig(warning_age_business_days=2, max_forecast_age_business_days=5)
    ref = date(2026, 12, 10)  # Jueves

    healthy = evaluate_forecast_freshness(date(2026, 12, 9), config=cfg, reference_date=ref)
    assert healthy.status == "healthy"
    assert healthy.age_business_days == 1
    assert healthy.operational_forecasts_enabled is True

    warning = evaluate_forecast_freshness(date(2026, 12, 7), config=cfg, reference_date=ref)
    assert warning.status == "warning"
    assert warning.age_business_days == 3
    assert warning.operational_forecasts_enabled is True

    stale = evaluate_forecast_freshness(date(2026, 12, 1), config=cfg, reference_date=ref)
    assert stale.status == "stale"
    assert stale.age_business_days == 7
    assert stale.operational_forecasts_enabled is False

    missing = evaluate_forecast_freshness(None, config=cfg, reference_date=ref)
    assert missing.status == "missing"
    assert missing.operational_forecasts_enabled is False


def test_ops_config_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError, match="warning_age_business_days"):
        OpsConfig(warning_age_business_days=6, max_forecast_age_business_days=5)


def test_data_corrections_log_is_append_only(tmp_path: Path) -> None:
    corr_path = tmp_path / "data_corrections.jsonl"
    rec = DataCorrectionRecord(
        correction_id="corr_001",
        reported_at_utc=datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        affected_source="BCCh F073.TCO.PRE.Z.D",
        affected_dates="2026-12-03",
        reason="Revisión oficial publicada por BCCh.",
        action_taken="Re-ingesta con nueva versión v20261210.",
        impact_on_published_artifacts="Actualizado forecast_v1; ledger previo intacto.",
        resolved_by="@surzua",
    )
    append_data_correction(rec, corr_path)
    loaded = load_data_corrections(corr_path)
    assert len(loaded) == 1
    assert loaded[0].correction_id == "corr_001"


def test_run_ops_pipeline_offline_freezes_ledger_and_builds_health(tmp_path: Path) -> None:
    # Crear estructura mínima válida con forecast_v1 y scenarios_v1
    f_dir = tmp_path / "artifacts" / "forecast_v1"
    s_dir = tmp_path / "artifacts" / "scenarios_v1"
    e_dir = tmp_path / "data" / "events"
    f_dir.mkdir(parents=True)
    s_dir.mkdir(parents=True)
    e_dir.mkdir(parents=True)

    (e_dir / "curated_events.jsonl").write_text('{"event_id":"ev1"}\n', encoding="utf-8")

    cutoff = date(2026, 12, 9)
    latest_df = pd.DataFrame(
        [
            {
                "forecast_id": "forecast_v1",
                "series_id": "F073.TCO.PRE.Z.D",
                "data_version": "v_ops_test",
                "model_id": "naive_zero_return",
                "model_name": "Nivel sin cambio (RW)",
                "model_version": "rw_v1",
                "horizon_obs": 1,
                "cutoff_date": cutoff,
                "reference_price_clp": 1020.0,
                "pred_return_q10": -0.01,
                "pred_return_q50": 0.0,
                "pred_return_q90": 0.01,
                "pred_price_q10": 1009.85,
                "pred_price_q50": 1020.0,
                "pred_price_q90": 1030.25,
                "dist_family": None,
            }
        ]
    )
    preds_df = pd.DataFrame(
        [
            {
                "cutoff_date": date(2026, 12, 9),
                "reference_price_clp": 1020.0,
                "target_date": date(2026, 12, 10),
                "actual_price_clp": 1024.0,
            }
        ]
    )
    empty_df = pd.DataFrame()
    latest_df.to_parquet(f_dir / "latest_forecasts.parquet", index=False)
    preds_df.to_parquet(f_dir / "predictions.parquet", index=False)
    for name in (
        "metrics_overall.parquet",
        "metrics_by_year.parquet",
        "shock_predictions.parquet",
        "shock_metrics.parquet",
        "shock_calibration.parquet",
        "distribution_calibration.parquet",
        "feature_importance.parquet",
        "benchmark_comparison.parquet",
    ):
        empty_df.to_parquet(f_dir / name, index=False)

    (f_dir / "manifest.json").write_text(
        json.dumps(
            {
                "forecast_id": "forecast_v1",
                "data_version": "v_ops_test",
                "latest_cutoff_date": "2026-12-09",
                "generated_at_santiago": "2026-12-09T20:00:00-03:00",
            }
        ),
        encoding="utf-8",
    )
    (s_dir / "manifest.json").write_text(
        json.dumps(
            {
                "scenarios_id": "scenarios_v1",
                "data_version": "v_ops_test",
                "latest_cutoff_date": "2026-12-10",
                "generated_at_santiago": "2026-12-10T20:00:00-03:00",
            }
        ),
        encoding="utf-8",
    )

    result = run_ops_pipeline(
        credentials=BCChCredentials(),
        config=OpsConfig(),
        root_dir=tmp_path,
        trigger="pytest_offline",
        skip_ingestion=True,
        skip_models=True,
        reference_date=date(2026, 12, 10),
    )

    assert result.run_record.overall_status == "success"
    assert result.run_record.newly_frozen_forecasts == 1
    assert result.run_record.total_ledger_entries == 1
    assert result.run_record.matured_ledger_entries == 1
    assert result.health_snapshot.operational_forecasts_enabled is True
    assert result.health_snapshot.forecast_ledger_intact is True

    # Verificar persistencia en disco
    loaded_health = load_health_snapshot(tmp_path / "artifacts" / "ops" / "health_status.json")
    assert loaded_health is not None
    assert loaded_health.latest_valid_bcch_date == date(2026, 12, 10)
    comp_df = components_health_to_dataframe(loaded_health)
    assert len(comp_df) >= 6

    runs = load_run_history(tmp_path / "artifacts" / "ops" / "run_history.jsonl")
    assert len(runs) == 1
    runs_df = run_history_to_dataframe(runs)
    assert runs_df.iloc[0]["trigger"] == "pytest_offline"

    impact = load_community_impact(tmp_path / "artifacts" / "ops" / "community_impact.json")
    assert impact.interviews_target == 5

    # Verificar que si la fecha de referencia avanza >5 días hábiles, degrada pronósticos
    stale_health = collect_system_health(
        root_dir=tmp_path,
        config=OpsConfig(),
        reference_date=date(2026, 12, 22),
    )
    assert stale_health.operational_forecasts_enabled is False
    assert stale_health.overall_status == "stale"


def test_run_ops_pipeline_events_and_tournament_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from radar_dolar.pipelines import (
        EventsLoadOutcome,
        ForecastLoadOutcome,
        ScenariosLoadOutcome,
        TournamentLoadOutcome,
    )

    monkeypatch.setattr(
        "radar_dolar.ops.pipeline.run_events_ingestion_pipeline",
        lambda *, processed_dir, fetch_live_feeds: EventsLoadOutcome(
            df=pd.DataFrame({"event_id": ["e1", "e2"]}),
            metadata={},
            mode="curated_only_fallback",
            message="Corpus de prueba.",
        ),
    )

    def _fake_tournament(
        *,
        credentials: object,
        config: object,
        raw_dir: Path,
        processed_dir: Path,
        artifacts_dir: Path,
        timezone: str,
        cutoff_hour: int,
    ) -> TournamentLoadOutcome:
        return TournamentLoadOutcome(
            predictions_df=pd.DataFrame({"cutoff_date": [date(2026, 12, 10)]}),
            metrics_overall_df=pd.DataFrame(),
            metrics_by_year_df=pd.DataFrame(),
            manifest={},
            mode="cached_fallback",
            message="Torneo de prueba.",
        )

    monkeypatch.setattr(
        "radar_dolar.ops.pipeline.get_tournament_with_fallback",
        _fake_tournament,
    )
    monkeypatch.setattr(
        "radar_dolar.ops.pipeline.get_forecasts_with_fallback",
        lambda **_: ForecastLoadOutcome(
            artifacts=None,
            mode="unavailable",
            message="Sin pronósticos.",
        ),
    )
    monkeypatch.setattr(
        "radar_dolar.ops.pipeline.get_scenarios_with_fallback",
        lambda **_: ScenariosLoadOutcome(
            artifacts=None,
            mode="unavailable",
            message="Sin escenarios.",
        ),
    )

    result = run_ops_pipeline(
        credentials=BCChCredentials(),
        config=OpsConfig(),
        root_dir=tmp_path,
        trigger="pytest_wiring",
        skip_ingestion=False,
        skip_models=False,
        reference_date=date(2026, 12, 10),
    )
    step_map = {s.step: s for s in result.run_record.steps}
    assert step_map["ingest_events"].status == "ok"
    assert "2 eventos" in step_map["ingest_events"].message
    assert step_map["run_tournament"].status == "ok"
