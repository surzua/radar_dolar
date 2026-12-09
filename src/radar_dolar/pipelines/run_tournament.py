"""Pipeline reproducible del Torneo de benchmarks (Etapa 2) y gestión de artefactos."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd

from radar_dolar.config import DEFAULT_CUTOFF_HOUR, DEFAULT_TIMEZONE
from radar_dolar.evaluation import (
    TournamentConfig,
    TournamentResult,
    load_tournament_config,
    run_benchmark_backtest,
)
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.pipelines.ingest_bcch import (
    DEFAULT_HISTORY_START_DATE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    get_usd_clp_history_with_fallback,
)

DEFAULT_ARTIFACTS_DIR = Path("artifacts/tournament_v1")
PREDICTIONS_FILE = "predictions.parquet"
METRICS_OVERALL_FILE = "metrics_overall.parquet"
METRICS_BY_YEAR_FILE = "metrics_by_year.parquet"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class TournamentLoadOutcome:
    """Resultado de ejecución o carga de artefactos del torneo para la UI."""

    predictions_df: pd.DataFrame | None
    metrics_overall_df: pd.DataFrame | None
    metrics_by_year_df: pd.DataFrame | None
    manifest: dict[str, Any]
    mode: Literal["live", "cached_fallback", "unavailable"]
    message: str
    error_detail: str | None = None


def save_tournament_artifacts(
    result: TournamentResult,
    *,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    generated_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Guarda predicciones, métricas y manifiesto JSON de forma atómica."""
    now_utc = (generated_at_utc or datetime.now(UTC)).astimezone(UTC)
    now_local = now_utc.astimezone(ZoneInfo(timezone))

    matured_count = (
        int(result.predictions_df["is_matured"].sum()) if not result.predictions_df.empty else 0
    )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "tournament_id": result.config.tournament_id,
        "data_version": result.data_version,
        "generated_at_utc": now_utc.isoformat(),
        "generated_at_santiago": now_local.isoformat(),
        "timezone": timezone,
        "config": result.config.to_dict(),
        "embargo_counts": {str(k): v for k, v in result.embargo_counts.items()},
        "total_predictions": len(result.predictions_df),
        "matured_predictions": matured_count,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in (
        (PREDICTIONS_FILE, result.predictions_df),
        (METRICS_OVERALL_FILE, result.metrics_overall_df),
        (METRICS_BY_YEAR_FILE, result.metrics_by_year_df),
    ):
        tmp_path = artifacts_dir / f".{filename}.tmp"
        final_path = artifacts_dir / filename
        frame.to_parquet(tmp_path, index=False)
        tmp_path.replace(final_path)

    tmp_manifest = artifacts_dir / f".{MANIFEST_FILE}.tmp"
    final_manifest = artifacts_dir / MANIFEST_FILE
    tmp_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_manifest.replace(final_manifest)
    return manifest


def load_tournament_artifacts(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]] | None:
    """Carga artefactos versionados del torneo si existen y son legibles."""
    paths = [
        artifacts_dir / PREDICTIONS_FILE,
        artifacts_dir / METRICS_OVERALL_FILE,
        artifacts_dir / METRICS_BY_YEAR_FILE,
        artifacts_dir / MANIFEST_FILE,
    ]
    if not all(path.exists() for path in paths):
        return None
    try:
        preds = pd.read_parquet(paths[0])
        if not preds.empty:
            preds["cutoff_date"] = pd.to_datetime(preds["cutoff_date"]).dt.date
            preds["target_date"] = pd.to_datetime(preds["target_date"]).dt.date
        overall = pd.read_parquet(paths[1])
        by_year = pd.read_parquet(paths[2])
        manifest = json.loads(paths[3].read_text(encoding="utf-8"))
        return preds, overall, by_year, manifest
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def get_tournament_with_fallback(
    credentials: BCChCredentials | None = None,
    *,
    config: TournamentConfig | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
) -> TournamentLoadOutcome:
    """Ejecuta el torneo desde la serie histórica disponible o cae a artefactos guardados."""
    cfg = config or load_tournament_config()
    history_outcome = get_usd_clp_history_with_fallback(
        credentials=credentials,
        series_id=cfg.series_id,
        start_date=DEFAULT_HISTORY_START_DATE,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        timezone=timezone,
        cutoff_hour=cutoff_hour,
    )

    if history_outcome.df is not None and not history_outcome.df.empty:
        data_version = str(history_outcome.metadata.get("version", "local_series"))
        result = run_benchmark_backtest(
            history_outcome.df,
            config=cfg,
            data_version=data_version,
        )
        now_utc = datetime.now(UTC)
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "tournament_id": cfg.tournament_id,
            "data_version": data_version,
            "generated_at_utc": now_utc.isoformat(),
            "generated_at_santiago": now_utc.astimezone(ZoneInfo(timezone)).isoformat(),
            "timezone": timezone,
            "config": cfg.to_dict(),
            "embargo_counts": {str(k): v for k, v in result.embargo_counts.items()},
            "total_predictions": len(result.predictions_df),
            "matured_predictions": int(result.predictions_df["is_matured"].sum()),
        }
        with contextlib.suppress(OSError):
            manifest = save_tournament_artifacts(
                result,
                artifacts_dir=artifacts_dir,
                timezone=timezone,
                generated_at_utc=now_utc,
            )

        mode: Literal["live", "cached_fallback"] = (
            "live" if history_outcome.mode == "live" else "cached_fallback"
        )
        msg = (
            "Torneo reproducido con la serie actualizada del BCCh."
            if mode == "live"
            else (
                "Torneo reproducido con la última serie procesada local (desactualizada): "
                f"{history_outcome.message}"
            )
        )
        return TournamentLoadOutcome(
            predictions_df=result.predictions_df,
            metrics_overall_df=result.metrics_overall_df,
            metrics_by_year_df=result.metrics_by_year_df,
            manifest=manifest,
            mode=mode,
            message=msg,
            error_detail=history_outcome.error_detail,
        )

    cached = load_tournament_artifacts(artifacts_dir=artifacts_dir)
    if cached is not None:
        return TournamentLoadOutcome(
            predictions_df=cached[0],
            metrics_overall_df=cached[1],
            metrics_by_year_df=cached[2],
            manifest=cached[3],
            mode="cached_fallback",
            message=(
                "No se pudo actualizar la serie del BCCh. Se muestran los últimos artefactos "
                "guardados del torneo (desactualizados)."
            ),
            error_detail=history_outcome.error_detail,
        )

    return TournamentLoadOutcome(
        predictions_df=None,
        metrics_overall_df=None,
        metrics_by_year_df=None,
        manifest={},
        mode="unavailable",
        message=(
            "No hay datos históricos ni artefactos previos disponibles para ejecutar el torneo."
        ),
        error_detail=history_outcome.error_detail,
    )
