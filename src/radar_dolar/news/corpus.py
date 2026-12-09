"""Carga del dataset curado, fusión y deduplicación del corpus de eventos (Etapa 4)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from radar_dolar.config import DEFAULT_CUTOFF_HOUR, DEFAULT_TIMEZONE
from radar_dolar.news.availability import resolve_event_availability
from radar_dolar.news.schema import (
    EventRecord,
    build_event_id,
    canonicalize_url,
    normalize_title_key,
)


@dataclass(frozen=True)
class CorpusMergeStats:
    """Resumen auditable de la fusión y deduplicación entre fuentes."""

    curated_loaded: int
    feed_loaded: int
    duplicates_removed: int
    invalid_curated_rows: int
    total_final: int


def load_curated_events(
    path: Path,
    *,
    captured_at_utc: datetime | None = None,
    target_timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
) -> tuple[list[EventRecord], int]:
    """Lee y valida el archivo JSONL curado de metadatos institucionales."""
    if not path.exists():
        return [], 0

    now_utc = (captured_at_utc or datetime.now(UTC)).astimezone(UTC)
    records: list[EventRecord] = []
    invalid_count = 0

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            avail = resolve_event_availability(
                published_at_raw=str(item["published_at_raw"]),
                original_timezone=str(item.get("original_timezone", target_timezone)),
                declared_precision=item.get("timestamp_precision"),
                target_timezone=target_timezone,
                cutoff_hour=cutoff_hour,
            )
            url = str(item["url"]).strip()
            canon_url = canonicalize_url(url)
            title = str(item["title"]).strip()
            source = str(item["source"]).strip()
            event_id = build_event_id(
                url=canon_url,
                source=source,
                published_date=avail.published_date,
                title=title,
            )
            rec = EventRecord(
                event_id=event_id,
                title=title,
                url=url,
                canonical_url=canon_url,
                source=source,
                source_id=str(item.get("source_id", "curated")),
                category=item["category"],
                origin="curated",
                published_at_raw=str(item["published_at_raw"]),
                original_timezone=str(item.get("original_timezone", target_timezone)),
                published_date=avail.published_date,
                published_at_utc=avail.published_at_utc,
                published_at_santiago=avail.published_at_santiago,
                timestamp_precision=avail.timestamp_precision,
                available_cutoff_date=avail.available_cutoff_date,
                available_at_utc=avail.available_at_utc,
                captured_at_utc=now_utc,
                license_note=str(item["license_note"]),
                excerpt=str(item.get("excerpt", "")),
            )
            records.append(rec)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            invalid_count += 1

    return records, invalid_count


def merge_and_deduplicate_events(
    curated_records: Sequence[EventRecord],
    feed_records: Sequence[EventRecord],
    *,
    invalid_curated_rows: int = 0,
) -> tuple[list[EventRecord], CorpusMergeStats]:
    """Fusiona registros curados y feeds eliminando duplicados con prioridad a curados.

    Reglas de deduplicación:
    1. Clave exacta ``(canonical_url, published_date)`` — captura el mismo comunicado
       en un feed RSS y en el archivo curado (por ejemplo ``monetary20261028a.htm``),
       permitiendo a la vez que distintos hitos históricos apunten a un mismo portal
       índice oficial en fechas distintas.
    2. Clave de metadatos ``(category, published_date, normalize_title_key(title))``.
    3. ``event_id`` único.
    """
    merged: list[EventRecord] = []
    seen_ids: set[str] = set()
    seen_url_date: set[tuple[str, str]] = set()
    seen_title_date: set[tuple[str, str, str]] = set()
    duplicates = 0

    for rec in list(curated_records) + list(feed_records):
        url_date_key = (rec.canonical_url, rec.published_date.isoformat())
        title_date_key = (
            rec.category,
            rec.published_date.isoformat(),
            normalize_title_key(rec.title),
        )
        if (
            rec.event_id in seen_ids
            or url_date_key in seen_url_date
            or title_date_key in seen_title_date
        ):
            duplicates += 1
            continue
        seen_ids.add(rec.event_id)
        seen_url_date.add(url_date_key)
        seen_title_date.add(title_date_key)
        merged.append(rec)

    merged.sort(key=lambda r: (r.available_cutoff_date, r.published_date, r.event_id), reverse=True)
    stats = CorpusMergeStats(
        curated_loaded=len(curated_records),
        feed_loaded=len(feed_records),
        duplicates_removed=duplicates,
        invalid_curated_rows=invalid_curated_rows,
        total_final=len(merged),
    )
    return merged, stats


def events_to_dataframe(records: Sequence[EventRecord]) -> pd.DataFrame:
    """Convierte una secuencia validada de ``EventRecord`` a DataFrame serializable."""
    if not records:
        return pd.DataFrame(
            columns=[
                "event_id",
                "title",
                "url",
                "canonical_url",
                "source",
                "source_id",
                "category",
                "origin",
                "published_at_raw",
                "original_timezone",
                "published_date",
                "published_at_utc",
                "published_at_santiago",
                "timestamp_precision",
                "available_cutoff_date",
                "available_at_utc",
                "captured_at_utc",
                "license_note",
                "excerpt",
            ]
        )

    rows = [
        {
            "event_id": r.event_id,
            "title": r.title,
            "url": r.url,
            "canonical_url": r.canonical_url,
            "source": r.source,
            "source_id": r.source_id,
            "category": r.category,
            "origin": r.origin,
            "published_at_raw": r.published_at_raw,
            "original_timezone": r.original_timezone,
            "published_date": r.published_date,
            "published_at_utc": r.published_at_utc.isoformat() if r.published_at_utc else None,
            "published_at_santiago": (
                r.published_at_santiago.isoformat() if r.published_at_santiago else None
            ),
            "timestamp_precision": r.timestamp_precision,
            "available_cutoff_date": r.available_cutoff_date,
            "available_at_utc": r.available_at_utc.isoformat(),
            "captured_at_utc": r.captured_at_utc.isoformat(),
            "license_note": r.license_note,
            "excerpt": r.excerpt,
        }
        for r in records
    ]
    return pd.DataFrame(rows)
