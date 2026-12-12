"""Pipeline reproducible de pronósticos probabilísticos y alertas (Etapa 3)."""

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
    ForecastConfig,
    ProbabilisticBacktestResult,
    compute_latest_cutoff_forecasts,
    load_forecast_config,
    run_probabilistic_backtest,
)
from radar_dolar.features import feature_catalog_to_dataframe
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.pipelines.ingest_bcch import (
    DEFAULT_HISTORY_START_DATE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    HistoryLoadOutcome,
    get_usd_clp_history_with_fallback,
)

DEFAULT_FORECAST_ARTIFACTS_DIR = Path("artifacts/forecast_v1")

FORECAST_ARTIFACT_FILES: dict[str, str] = {
    "predictions": "predictions.parquet",
    "metrics_overall": "metrics_overall.parquet",
    "metrics_by_year": "metrics_by_year.parquet",
    "latest_forecasts": "latest_forecasts.parquet",
    "shock_predictions": "shock_predictions.parquet",
    "shock_metrics": "shock_metrics.parquet",
    "shock_calibration": "shock_calibration.parquet",
    "distribution_calibration": "distribution_calibration.parquet",
    "feature_importance": "feature_importance.parquet",
    "benchmark_comparison": "benchmark_comparison.parquet",
}
FORECAST_MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class ForecastArtifacts:
    """Conjunto completo de tablas y manifiesto cargados desde disco o memoria."""

    predictions_df: pd.DataFrame
    metrics_overall_df: pd.DataFrame
    metrics_by_year_df: pd.DataFrame
    latest_forecasts_df: pd.DataFrame
    shock_predictions_df: pd.DataFrame
    shock_metrics_df: pd.DataFrame
    shock_calibration_df: pd.DataFrame
    distribution_calibration_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    benchmark_comparison_df: pd.DataFrame
    manifest: dict[str, Any]


@dataclass(frozen=True)
class ForecastLoadOutcome:
    """Resultado explícito de carga o ejecución del pipeline de Etapa 3 para la UI."""

    artifacts: ForecastArtifacts | None
    mode: Literal["live", "precomputed", "cached_fallback", "unavailable"]
    message: str
    error_detail: str | None = None


def _build_manifest(
    result: ProbabilisticBacktestResult,
    *,
    timezone: str,
    generated_at_utc: datetime,
) -> dict[str, Any]:
    now_utc = generated_at_utc.astimezone(UTC)
    now_local = now_utc.astimezone(ZoneInfo(timezone))

    latest_cutoff_date: str | None = None
    latest_ref_price: float | None = None
    if not result.latest_forecasts_df.empty:
        latest_cutoff_date = str(result.latest_forecasts_df["cutoff_date"].iloc[0])
        latest_ref_price = float(result.latest_forecasts_df["reference_price_clp"].iloc[0])

    matured_count = (
        int(result.predictions_df["is_matured"].sum()) if not result.predictions_df.empty else 0
    )

    return {
        "schema_version": 1,
        "forecast_id": result.config.forecast_id,
        "data_version": result.data_version,
        "generated_at_utc": now_utc.isoformat(),
        "generated_at_santiago": now_local.isoformat(),
        "timezone": timezone,
        "latest_cutoff_date": latest_cutoff_date,
        "latest_reference_price_clp": latest_ref_price,
        "config": result.config.to_dict(),
        "embargo_counts": {str(k): v for k, v in result.embargo_counts.items()},
        "crossing_summary": result.crossing_summary,
        "shock_decision_thresholds_dev": result.shock_decision_thresholds,
        "total_predictions": len(result.predictions_df),
        "matured_predictions": matured_count,
        "feature_catalog_count": len(feature_catalog_to_dataframe()),
    }


def _result_to_artifacts(
    result: ProbabilisticBacktestResult,
    manifest: dict[str, Any],
) -> ForecastArtifacts:
    return ForecastArtifacts(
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


def save_forecast_artifacts(
    result: ProbabilisticBacktestResult,
    *,
    artifacts_dir: Path = DEFAULT_FORECAST_ARTIFACTS_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    generated_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Guarda atómicamente todas las tablas Parquet y el manifiesto JSON de Etapa 3."""
    now_utc = (generated_at_utc or datetime.now(UTC)).astimezone(UTC)
    manifest = _build_manifest(result, timezone=timezone, generated_at_utc=now_utc)

    frames: dict[str, pd.DataFrame] = {
        "predictions": result.predictions_df,
        "metrics_overall": result.metrics_overall_df,
        "metrics_by_year": result.metrics_by_year_df,
        "latest_forecasts": result.latest_forecasts_df,
        "shock_predictions": result.shock_predictions_df,
        "shock_metrics": result.shock_metrics_df,
        "shock_calibration": result.shock_calibration_df,
        "distribution_calibration": result.distribution_calibration_df,
        "feature_importance": result.feature_importance_df,
        "benchmark_comparison": result.benchmark_comparison_df,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for key, filename in FORECAST_ARTIFACT_FILES.items():
        tmp_path = artifacts_dir / f".{filename}.tmp"
        final_path = artifacts_dir / filename
        frames[key].to_parquet(tmp_path, index=False)
        tmp_path.replace(final_path)

    tmp_manifest = artifacts_dir / f".{FORECAST_MANIFEST_FILE}.tmp"
    final_manifest = artifacts_dir / FORECAST_MANIFEST_FILE
    tmp_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_manifest.replace(final_manifest)
    return manifest


def _restore_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in ("cutoff_date", "target_date"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col]).dt.date
    return out


def load_forecast_artifacts(
    artifacts_dir: Path = DEFAULT_FORECAST_ARTIFACTS_DIR,
) -> ForecastArtifacts | None:
    """Carga los artefactos precalculados de Etapa 3 si existen y son legibles."""
    manifest_path = artifacts_dir / FORECAST_MANIFEST_FILE
    if not manifest_path.exists():
        return None
    for filename in FORECAST_ARTIFACT_FILES.values():
        if not (artifacts_dir / filename).exists():
            return None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        loaded = {
            key: _restore_date_columns(pd.read_parquet(artifacts_dir / filename))
            for key, filename in FORECAST_ARTIFACT_FILES.items()
        }
    except (OSError, ValueError, json.JSONDecodeError):
        return None

    return ForecastArtifacts(
        predictions_df=loaded["predictions"],
        metrics_overall_df=loaded["metrics_overall"],
        metrics_by_year_df=loaded["metrics_by_year"],
        latest_forecasts_df=loaded["latest_forecasts"],
        shock_predictions_df=loaded["shock_predictions"],
        shock_metrics_df=loaded["shock_metrics"],
        shock_calibration_df=loaded["shock_calibration"],
        distribution_calibration_df=loaded["distribution_calibration"],
        feature_importance_df=loaded["feature_importance"],
        benchmark_comparison_df=loaded["benchmark_comparison"],
        manifest=manifest,
    )


def get_forecasts_with_fallback(
    credentials: BCChCredentials | None = None,
    *,
    config: ForecastConfig | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    artifacts_dir: Path = DEFAULT_FORECAST_ARTIFACTS_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
    force_recompute: bool = False,
    allow_live_retrain: bool = True,
    history_outcome: HistoryLoadOutcome | None = None,
) -> ForecastLoadOutcome:
    """Sirve artefactos precalculados vigentes o ejecuta el backtest probabilístico."""
    cfg = config or load_forecast_config()
    cached = load_forecast_artifacts(artifacts_dir=artifacts_dir)

    # En la app pública (allow_live_retrain=False), si existen artefactos precalculados y no se
    # solicitó recálculo explícito, se sirven sin reentrenar en cada visita (Sección 12 roadmap).
    if not force_recompute and not allow_live_retrain and cached is not None:
        cached_date = cached.manifest.get("latest_cutoff_date", "n/d")
        return ForecastLoadOutcome(
            artifacts=cached,
            mode="precomputed",
            message=(
                f"Artefactos precalculados servidos al instante (corte {cached_date}). "
                "Pulsa «Recalcular modelos» o ejecuta el CLI para actualizar con nuevos datos."
            ),
        )

    resolved_history = history_outcome or get_usd_clp_history_with_fallback(
        credentials=credentials,
        series_id=cfg.series_id,
        start_date=DEFAULT_HISTORY_START_DATE,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        timezone=timezone,
        cutoff_hour=cutoff_hour,
    )

    if resolved_history.df is not None and not resolved_history.df.empty:
        data_version = str(resolved_history.metadata.get("version", "local_series"))
        history_max_date = str(
            pd.to_datetime(resolved_history.df["observation_date"]).dt.date.max().isoformat()
        )

        # Reutilizar artefactos precalculados si coinciden fecha máxima y configuración
        if (
            not force_recompute
            and cached is not None
            and cached.manifest.get("latest_cutoff_date") == history_max_date
            and cached.manifest.get("config") == cfg.to_dict()
        ):
            mode: Literal["precomputed", "cached_fallback"] = (
                "precomputed" if resolved_history.mode == "live" else "cached_fallback"
            )
            msg = (
                "Artefactos precalculados vigentes servidos sin reentrenar en cada visita."
                if mode == "precomputed"
                else (
                    "Artefactos precalculados alineados con la última serie local "
                    f"(desactualizada): {resolved_history.message}"
                )
            )
            return ForecastLoadOutcome(
                artifacts=cached,
                mode=mode,
                message=msg,
                error_detail=resolved_history.error_detail,
            )

        result = run_probabilistic_backtest(
            resolved_history.df,
            config=cfg,
            data_version=data_version,
        )
        now_utc = datetime.now(UTC)
        manifest = _build_manifest(result, timezone=timezone, generated_at_utc=now_utc)
        with contextlib.suppress(OSError):
            manifest = save_forecast_artifacts(
                result,
                artifacts_dir=artifacts_dir,
                timezone=timezone,
                generated_at_utc=now_utc,
            )

        artifacts = _result_to_artifacts(result, manifest)
        run_mode: Literal["live", "cached_fallback"] = (
            "live" if resolved_history.mode == "live" else "cached_fallback"
        )
        msg = (
            "Pronósticos probabilísticos y alertas recalculados con la serie actualizada BCCh."
            if run_mode == "live"
            else (
                "Pronósticos probabilísticos ejecutados con la última serie local "
                f"(desactualizada): {resolved_history.message}"
            )
        )
        return ForecastLoadOutcome(
            artifacts=artifacts,
            mode=run_mode,
            message=msg,
            error_detail=resolved_history.error_detail,
        )

    if cached is not None:
        return ForecastLoadOutcome(
            artifacts=cached,
            mode="cached_fallback",
            message=(
                "No se pudo actualizar la serie del BCCh. Se muestran los últimos artefactos "
                "precalculados de pronóstico (desactualizados)."
            ),
            error_detail=resolved_history.error_detail,
        )

    return ForecastLoadOutcome(
        artifacts=None,
        mode="unavailable",
        message=("No hay serie histórica ni artefactos precalculados disponibles para Etapa 3."),
        error_detail=resolved_history.error_detail,
    )


def refresh_latest_forecasts_lightweight(
    credentials: BCChCredentials | None = None,
    *,
    config: ForecastConfig | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    artifacts_dir: Path = DEFAULT_FORECAST_ARTIFACTS_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
    force_recompute: bool = False,
    history_outcome: HistoryLoadOutcome | None = None,
) -> ForecastLoadOutcome:
    """Actualiza solo el último corte vigente sin reescribir el backtest histórico completo.

    Preserva intacto ``predictions.parquet`` y las tablas agregadas del backtest semanal/mensual,
    actualizando atómicamente únicamente ``latest_forecasts.parquet``, los registros del último
    corte en ``shock_predictions.parquet`` y ``manifest.json``.
    """
    cfg = config or load_forecast_config()
    cached = load_forecast_artifacts(artifacts_dir=artifacts_dir)
    if cached is None:
        return get_forecasts_with_fallback(
            credentials=credentials,
            config=cfg,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            artifacts_dir=artifacts_dir,
            timezone=timezone,
            cutoff_hour=cutoff_hour,
            force_recompute=force_recompute,
            allow_live_retrain=True,
            history_outcome=history_outcome,
        )

    resolved_history = history_outcome or get_usd_clp_history_with_fallback(
        credentials=credentials,
        series_id=cfg.series_id,
        start_date=DEFAULT_HISTORY_START_DATE,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        timezone=timezone,
        cutoff_hour=cutoff_hour,
    )
    if resolved_history.df is None or resolved_history.df.empty:
        return ForecastLoadOutcome(
            artifacts=cached,
            mode="cached_fallback",
            message=(
                "No se pudo actualizar la serie del BCCh; se preservan los artefactos vigentes."
            ),
            error_detail=resolved_history.error_detail,
        )

    data_version = str(resolved_history.metadata.get("version", "local_series"))
    history_max_date = str(
        pd.to_datetime(resolved_history.df["observation_date"]).dt.date.max().isoformat()
    )
    if (
        not force_recompute
        and cached.manifest.get("latest_cutoff_date") == history_max_date
        and cached.manifest.get("config") == cfg.to_dict()
    ):
        reuse_mode: Literal["precomputed", "cached_fallback"] = (
            "precomputed" if resolved_history.mode == "live" else "cached_fallback"
        )
        return ForecastLoadOutcome(
            artifacts=cached,
            mode=reuse_mode,
            message="Pronósticos vigentes al día (refresco diario liviano sin recálculo).",
            error_detail=resolved_history.error_detail,
        )

    latest_df, latest_shocks_df = compute_latest_cutoff_forecasts(
        resolved_history.df,
        config=cfg,
        data_version=data_version,
    )
    if latest_df.empty:
        return ForecastLoadOutcome(
            artifacts=cached,
            mode="cached_fallback",
            message="No hubo suficientes observaciones para emitir el corte vigente.",
            error_detail=resolved_history.error_detail,
        )

    updated_shocks_df = cached.shock_predictions_df
    if not latest_shocks_df.empty:
        latest_shock_date = pd.to_datetime(latest_shocks_df["cutoff_date"]).dt.date.iloc[0]
        if updated_shocks_df.empty:
            updated_shocks_df = latest_shocks_df.copy()
        else:
            prev_dates = pd.to_datetime(updated_shocks_df["cutoff_date"]).dt.date
            keep_prev = updated_shocks_df.loc[prev_dates != latest_shock_date]
            updated_shocks_df = pd.concat(
                [keep_prev, latest_shocks_df], ignore_index=True
            ).reset_index(drop=True)

    now_utc = datetime.now(UTC)
    now_local = now_utc.astimezone(ZoneInfo(timezone))
    updated_manifest = dict(cached.manifest)
    updated_manifest.setdefault(
        "backtest_last_full_cutoff_date",
        cached.manifest.get("latest_cutoff_date"),
    )
    updated_manifest["data_version"] = data_version
    updated_manifest["generated_at_utc"] = now_utc.isoformat()
    updated_manifest["generated_at_santiago"] = now_local.isoformat()
    updated_manifest["latest_cutoff_date"] = str(latest_df["cutoff_date"].iloc[0])
    updated_manifest["latest_reference_price_clp"] = float(latest_df["reference_price_clp"].iloc[0])
    updated_manifest["refresh_mode"] = "daily_light"

    with contextlib.suppress(OSError):
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        for filename, frame in (
            (FORECAST_ARTIFACT_FILES["latest_forecasts"], latest_df),
            (FORECAST_ARTIFACT_FILES["shock_predictions"], updated_shocks_df),
        ):
            tmp_path = artifacts_dir / f".{filename}.tmp"
            frame.to_parquet(tmp_path, index=False)
            tmp_path.replace(artifacts_dir / filename)

        tmp_man = artifacts_dir / f".{FORECAST_MANIFEST_FILE}.tmp"
        tmp_man.write_text(
            json.dumps(updated_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_man.replace(artifacts_dir / FORECAST_MANIFEST_FILE)

    updated_artifacts = ForecastArtifacts(
        predictions_df=cached.predictions_df,
        metrics_overall_df=cached.metrics_overall_df,
        metrics_by_year_df=cached.metrics_by_year_df,
        latest_forecasts_df=latest_df,
        shock_predictions_df=updated_shocks_df,
        shock_metrics_df=cached.shock_metrics_df,
        shock_calibration_df=cached.shock_calibration_df,
        distribution_calibration_df=cached.distribution_calibration_df,
        feature_importance_df=cached.feature_importance_df,
        benchmark_comparison_df=cached.benchmark_comparison_df,
        manifest=updated_manifest,
    )
    run_mode: Literal["live", "cached_fallback"] = (
        "live" if resolved_history.mode == "live" else "cached_fallback"
    )
    return ForecastLoadOutcome(
        artifacts=updated_artifacts,
        mode=run_mode,
        message=(
            f"Corte vigente {updated_manifest['latest_cutoff_date']} actualizado en modo "
            "diario liviano (sin reescribir predictions.parquet histórico)."
        ),
        error_detail=resolved_history.error_detail,
    )
