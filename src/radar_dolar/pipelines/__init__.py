"""Pipelines reproducibles de ingestión, validación, torneo y pronósticos ML."""

from radar_dolar.pipelines.ingest_bcch import (
    DEFAULT_HISTORY_START_DATE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    HistoryLoadOutcome,
    get_usd_clp_history_with_fallback,
    load_processed_history,
    run_bcch_history_pipeline,
)
from radar_dolar.pipelines.ingest_events import (
    EventsLoadOutcome,
    get_events_with_fallback,
    load_processed_events,
    run_events_ingestion_pipeline,
    save_events_catalog,
)
from radar_dolar.pipelines.run_ablation import (
    DEFAULT_ABLATION_ARTIFACTS_DIR,
    AblationArtifacts,
    AblationLoadOutcome,
    get_ablation_with_fallback,
    load_ablation_artifacts,
    resolve_extractor,
    save_ablation_artifacts,
)
from radar_dolar.pipelines.run_forecasts import (
    DEFAULT_FORECAST_ARTIFACTS_DIR,
    ForecastArtifacts,
    ForecastLoadOutcome,
    get_forecasts_with_fallback,
    load_forecast_artifacts,
    save_forecast_artifacts,
)
from radar_dolar.pipelines.run_scenarios import (
    DEFAULT_SCENARIOS_ARTIFACTS_DIR,
    ScenarioArtifacts,
    ScenariosLoadOutcome,
    get_scenarios_with_fallback,
    load_scenario_artifacts,
    save_scenario_artifacts,
)
from radar_dolar.pipelines.run_tournament import (
    DEFAULT_ARTIFACTS_DIR,
    TournamentLoadOutcome,
    get_tournament_with_fallback,
    load_tournament_artifacts,
    save_tournament_artifacts,
)

__all__ = [
    "AblationArtifacts",
    "AblationLoadOutcome",
    "DEFAULT_ABLATION_ARTIFACTS_DIR",
    "DEFAULT_ARTIFACTS_DIR",
    "DEFAULT_FORECAST_ARTIFACTS_DIR",
    "DEFAULT_HISTORY_START_DATE",
    "DEFAULT_PROCESSED_DIR",
    "DEFAULT_RAW_DIR",
    "DEFAULT_SCENARIOS_ARTIFACTS_DIR",
    "EventsLoadOutcome",
    "ForecastArtifacts",
    "ForecastLoadOutcome",
    "HistoryLoadOutcome",
    "ScenarioArtifacts",
    "ScenariosLoadOutcome",
    "TournamentLoadOutcome",
    "get_ablation_with_fallback",
    "get_events_with_fallback",
    "get_forecasts_with_fallback",
    "get_scenarios_with_fallback",
    "get_tournament_with_fallback",
    "get_usd_clp_history_with_fallback",
    "load_ablation_artifacts",
    "load_forecast_artifacts",
    "load_processed_events",
    "load_processed_history",
    "load_scenario_artifacts",
    "load_tournament_artifacts",
    "resolve_extractor",
    "run_bcch_history_pipeline",
    "run_events_ingestion_pipeline",
    "save_ablation_artifacts",
    "save_events_catalog",
    "save_forecast_artifacts",
    "save_scenario_artifacts",
    "save_tournament_artifacts",
]
