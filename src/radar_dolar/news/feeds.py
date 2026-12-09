"""Conector idempotente de feeds institucionales RSS/Atom permitidos (Etapa 4).

Características:
- Solo consulta feeds declarados en ``configs/events_sources.toml`` con licencia explícita.
- Guarda snapshots XML crudos inmutables en ``data/raw/events/`` sin sobrescribir capturas.
- Soporta UTF-8 con BOM (como los feeds oficiales de la Reserva Federal), RSS 2.0 y Atom.
- Nunca almacena textos completos protegidos; acota extractos solo si ``allow_excerpt=True``.
"""

from __future__ import annotations

import contextlib
import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

from radar_dolar.config import DEFAULT_CUTOFF_HOUR, DEFAULT_TIMEZONE
from radar_dolar.news.availability import resolve_event_availability
from radar_dolar.news.schema import (
    EventRecord,
    FeedSourceConfig,
    build_event_id,
    canonicalize_url,
)

DEFAULT_RAW_EVENTS_DIR = Path("data/raw/events")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class FeedFetchResult:
    """Resultado auditable de la consulta a un feed institucional."""

    source_id: str
    source_name: str
    ok: bool
    records: tuple[EventRecord, ...]
    raw_snapshot_path: Path | None = None
    error_message: str | None = None


def _clean_excerpt(raw_text: str | None, *, allow_excerpt: bool, max_chars: int = 260) -> str:
    if not allow_excerpt or not raw_text:
        return ""
    unescaped = html.unescape(raw_text)
    plain = _HTML_TAG_RE.sub(" ", unescaped)
    normalized = re.sub(r"\s+", " ", plain).strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 1].rstrip() + "…"


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _find_child_text(elem: ET.Element, candidate_names: tuple[str, ...]) -> str | None:
    for child in elem:
        name = _strip_ns(child.tag).lower()
        if name in candidate_names and child.text and child.text.strip():
            return child.text.strip()
    return None


def _find_atom_link(entry: ET.Element) -> str | None:
    for child in entry:
        if _strip_ns(child.tag).lower() == "link":
            href = child.attrib.get("href")
            if href and href.strip():
                return href.strip()
            if child.text and child.text.strip():
                return child.text.strip()
    return None


def parse_rss_or_atom_xml(
    xml_bytes: bytes,
    *,
    feed: FeedSourceConfig,
    captured_at_utc: datetime,
    target_timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
) -> list[EventRecord]:
    """Parsea un documento RSS 2.0 o Atom y valida cada ítem con Pydantic."""
    text = xml_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        msg = f"Feed vacío para {feed.source_id}."
        raise ValueError(msg)

    root = ET.fromstring(text)
    root_name = _strip_ns(root.tag).lower()

    raw_items: list[tuple[str, str, str, str | None]] = []
    if root_name == "feed":
        # Atom
        for elem in root:
            if _strip_ns(elem.tag).lower() != "entry":
                continue
            title = _find_child_text(elem, ("title",))
            link = _find_atom_link(elem)
            pub = _find_child_text(elem, ("published", "updated"))
            summary = _find_child_text(elem, ("summary", "content"))
            if title and link and pub:
                raw_items.append((title, link, pub, summary))
    else:
        # RSS 2.0 / RSS 1.0
        for elem in root.iter():
            if _strip_ns(elem.tag).lower() != "item":
                continue
            title = _find_child_text(elem, ("title",))
            link = _find_child_text(elem, ("link", "guid"))
            pub = _find_child_text(elem, ("pubdate", "date", "published"))
            desc = _find_child_text(elem, ("description", "summary"))
            if title and link and pub:
                raw_items.append((title, link, pub, desc))

    records: list[EventRecord] = []
    cap_utc = captured_at_utc.astimezone(UTC)

    for title, link, pub_raw, desc in raw_items[: feed.max_items]:
        try:
            avail = resolve_event_availability(
                published_at_raw=pub_raw,
                original_timezone=feed.original_timezone,
                declared_precision=None,
                target_timezone=target_timezone,
                cutoff_hour=cutoff_hour,
            )
            canon_url = canonicalize_url(link)
            event_id = build_event_id(
                url=canon_url,
                source=feed.source_name,
                published_date=avail.published_date,
                title=title,
            )
            record = EventRecord(
                event_id=event_id,
                title=title[:280],
                url=link.strip(),
                canonical_url=canon_url,
                source=feed.source_name,
                source_id=feed.source_id,
                category=feed.category,
                origin="rss_feed",
                published_at_raw=pub_raw,
                original_timezone=feed.original_timezone,
                published_date=avail.published_date,
                published_at_utc=avail.published_at_utc,
                published_at_santiago=avail.published_at_santiago,
                timestamp_precision=avail.timestamp_precision,
                available_cutoff_date=avail.available_cutoff_date,
                available_at_utc=avail.available_at_utc,
                captured_at_utc=cap_utc,
                license_note=feed.license_note,
                excerpt=_clean_excerpt(desc, allow_excerpt=feed.allow_excerpt),
            )
            records.append(record)
        except ValueError:
            # Ítems con fecha o URL corrupta se omiten sin botar todo el feed
            continue

    return records


def save_raw_feed_snapshot(
    xml_bytes: bytes,
    *,
    source_id: str,
    captured_at_utc: datetime,
    raw_dir: Path = DEFAULT_RAW_EVENTS_DIR,
) -> Path:
    """Guarda snapshot XML crudo inmutable sin sobrescribir capturas previas."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = captured_at_utc.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    safe_source = re.sub(r"[^a-zA-Z0-9_-]+", "_", source_id)
    target = raw_dir / f"feed_{safe_source}_{stamp}.xml"
    counter = 1
    while target.exists():
        target = raw_dir / f"feed_{safe_source}_{stamp}_{counter}.xml"
        counter += 1
    target.write_bytes(xml_bytes)
    return target


def fetch_feed_events(
    feed: FeedSourceConfig,
    *,
    raw_dir: Path = DEFAULT_RAW_EVENTS_DIR,
    session: requests.Session | None = None,
    as_of_utc: datetime | None = None,
    target_timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
) -> FeedFetchResult:
    """Descarga, respalda en crudo y parsea un feed institucional permitido."""
    now_utc = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
    http = session or requests.Session()
    headers = {"User-Agent": "radar-dolar-cl/0.4 (educational research)"}

    try:
        response = http.get(feed.url, timeout=feed.timeout_seconds, headers=headers)
        response.raise_for_status()
        xml_bytes = response.content
    except requests.RequestException as exc:
        return FeedFetchResult(
            source_id=feed.source_id,
            source_name=feed.source_name,
            ok=False,
            records=(),
            error_message=f"Error HTTP/red consultando {feed.source_id}: {exc}",
        )

    snapshot_path: Path | None = None
    with contextlib.suppress(OSError):
        snapshot_path = save_raw_feed_snapshot(
            xml_bytes,
            source_id=feed.source_id,
            captured_at_utc=now_utc,
            raw_dir=raw_dir,
        )

    try:
        records = parse_rss_or_atom_xml(
            xml_bytes,
            feed=feed,
            captured_at_utc=now_utc,
            target_timezone=target_timezone,
            cutoff_hour=cutoff_hour,
        )
    except (ET.ParseError, ValueError) as exc:
        return FeedFetchResult(
            source_id=feed.source_id,
            source_name=feed.source_name,
            ok=False,
            records=(),
            raw_snapshot_path=snapshot_path,
            error_message=f"Error parseando XML de {feed.source_id}: {exc}",
        )

    return FeedFetchResult(
        source_id=feed.source_id,
        source_name=feed.source_name,
        ok=True,
        records=tuple(records),
        raw_snapshot_path=snapshot_path,
    )
