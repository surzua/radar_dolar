"""Pipeline idempotente de ingestión, validación y publicación del corpus de eventos (Etapa 4)."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from radar_dolar.news import (
    DEFAULT_RAW_EVENTS_DIR,
    EventRecord,
    EventsConfig,
    FeedFetchResult,
    events_to_dataframe,
    fetch_feed_events,
    load_curated_events,
    load_events_config,
    merge_and_deduplicate_events,
)
from radar_dolar.pipelines.ingest_bcch import DEFAULT_PROCESSED_DIR

EVENTS_PARQUET_FILENAME = "events_catalog.parquet"
EVENTS_METADATA_FILENAME = "events_catalog_metadata.json"


@dataclass(frozen=True)
class EventsLoadOutcome:
    """Resultado explícito de la carga o actualización del corpus de eventos para la UI."""

    df: pd.DataFrame | None
    metadata: dict[str, Any]
    mode: Literal[
        "live_feeds_plus_curated",
        "curated_only_fallback",
        "cached_fallback",
        "unavailable",
    ]
    message: str
    error_detail: str | None = None


def save_events_catalog(
    events_df: pd.DataFrame,
    metadata: dict[str, Any],
    *,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> tuple[Path, Path]:
    """Escribe atómicamente el corpus normalizado Parquet y su manifiesto JSON."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = processed_dir / EVENTS_PARQUET_FILENAME
    meta_path = processed_dir / EVENTS_METADATA_FILENAME

    tmp_parquet = processed_dir / f".{EVENTS_PARQUET_FILENAME}.tmp"
    events_df.to_parquet(tmp_parquet, index=False)
    tmp_parquet.replace(parquet_path)

    tmp_meta = processed_dir / f".{EVENTS_METADATA_FILENAME}.tmp"
    tmp_meta.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_meta.replace(meta_path)
    return parquet_path, meta_path


def load_processed_events(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Carga el catálogo procesado local de eventos si existe y es legible."""
    parquet_path = processed_dir / EVENTS_PARQUET_FILENAME
    meta_path = processed_dir / EVENTS_METADATA_FILENAME
    if not parquet_path.exists() or not meta_path.exists():
        return None
    try:
        df = pd.read_parquet(parquet_path)
        if not df.empty:
            df["published_date"] = pd.to_datetime(df["published_date"]).dt.date
            df["available_cutoff_date"] = pd.to_datetime(df["available_cutoff_date"]).dt.date
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return df, meta
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def run_events_ingestion_pipeline(
    *,
    config: EventsConfig | None = None,
    raw_dir: Path = DEFAULT_RAW_EVENTS_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    fetch_live_feeds: bool = True,
    session: requests.Session | None = None,
    as_of_utc: datetime | None = None,
) -> EventsLoadOutcome:
    """Combina dataset curado y feeds institucionales permitidos con degradación controlada."""
    cfg = config or load_events_config()
    now_utc = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
    now_local = now_utc.astimezone(ZoneInfo(cfg.timezone))

    curated_records, invalid_curated = load_curated_events(
        cfg.curated_events_path,
        captured_at_utc=now_utc,
        target_timezone=cfg.timezone,
        cutoff_hour=cfg.cutoff_hour,
    )

    feed_results: list[FeedFetchResult] = []
    feed_records: list[EventRecord] = []
    enabled_feeds = [f for f in cfg.feeds if f.enabled]

    if fetch_live_feeds and enabled_feeds:
        active_session = session or requests.Session()
        for feed in enabled_feeds:
            res = fetch_feed_events(
                feed,
                raw_dir=raw_dir,
                session=active_session,
                as_of_utc=now_utc,
                target_timezone=cfg.timezone,
                cutoff_hour=cfg.cutoff_hour,
            )
            feed_results.append(res)
            if res.ok:
                feed_records.extend(res.records)

    merged_records, merge_stats = merge_and_deduplicate_events(
        curated_records,
        feed_records,
        invalid_curated_rows=invalid_curated,
    )
    events_df = events_to_dataframe(merged_records)

    feeds_ok = sum(1 for r in feed_results if r.ok)
    feeds_failed = [r for r in feed_results if not r.ok]

    if events_df.empty:
        cached = load_processed_events(processed_dir=processed_dir)
        if cached is not None:
            return EventsLoadOutcome(
                df=cached[0],
                metadata=cached[1],
                mode="cached_fallback",
                message="Se cargó el último catálogo local procesado de eventos (respaldo).",
            )
        return EventsLoadOutcome(
            df=None,
            metadata={},
            mode="unavailable",
            message="No existen eventos curados ni feeds disponibles para construir la cronología.",
        )

    by_category = {
        str(k): int(v) for k, v in events_df["category"].value_counts().sort_index().items()
    }
    by_precision = {
        str(k): int(v)
        for k, v in events_df["timestamp_precision"].value_counts().sort_index().items()
    }
    version_tag = f"v{now_utc.strftime('%Y%m%dT%H%M%SZ')}"

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "corpus_id": cfg.corpus_id,
        "version": version_tag,
        "timezone": cfg.timezone,
        "cutoff_hour": cfg.cutoff_hour,
        "captured_at_utc": now_utc.isoformat(),
        "captured_at_santiago": now_local.isoformat(),
        "total_events": merge_stats.total_final,
        "curated_loaded": merge_stats.curated_loaded,
        "feed_loaded": merge_stats.feed_loaded,
        "duplicates_removed": merge_stats.duplicates_removed,
        "invalid_curated_rows": merge_stats.invalid_curated_rows,
        "by_category": by_category,
        "by_precision": by_precision,
        "min_published_date": str(events_df["published_date"].min()),
        "max_published_date": str(events_df["published_date"].max()),
        "feed_statuses": [
            {
                "source_id": r.source_id,
                "source_name": r.source_name,
                "ok": r.ok,
                "items_parsed": len(r.records),
                "raw_snapshot": r.raw_snapshot_path.name if r.raw_snapshot_path else None,
                "error_message": r.error_message,
            }
            for r in feed_results
        ],
    }

    with contextlib.suppress(OSError):
        save_events_catalog(events_df, metadata, processed_dir=processed_dir)

    error_detail = (
        "; ".join(r.error_message or r.source_id for r in feeds_failed) if feeds_failed else None
    )

    if fetch_live_feeds and feeds_ok > 0:
        msg = (
            f"Corpus actualizado: {merge_stats.curated_loaded} eventos curados + "
            f"{merge_stats.feed_loaded} ítems de {feeds_ok}/{len(enabled_feeds)} feeds oficiales "
            f"({merge_stats.total_final} únicos tras deduplicación)."
        )
        mode: Literal["live_feeds_plus_curated", "curated_only_fallback"] = (
            "live_feeds_plus_curated"
        )
    else:
        msg = f"Mostrando corpus curado verificado ({merge_stats.total_final} eventos). " + (
            "No se pudieron actualizar feeds RSS en vivo en este momento."
            if fetch_live_feeds and enabled_feeds
            else "Consulta de feeds en vivo desactivada."
        )
        mode = "curated_only_fallback"

    return EventsLoadOutcome(
        df=events_df,
        metadata=metadata,
        mode=mode,
        message=msg,
        error_detail=error_detail,
    )


def get_events_with_fallback(
    *,
    config: EventsConfig | None = None,
    raw_dir: Path = DEFAULT_RAW_EVENTS_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    fetch_live_feeds: bool = True,
    session: requests.Session | None = None,
) -> EventsLoadOutcome:
    """Punto de entrada resiliente para la UI y CLI de Etapa 4."""
    return run_events_ingestion_pipeline(
        config=config,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        fetch_live_feeds=fetch_live_feeds,
        session=session,
    )
