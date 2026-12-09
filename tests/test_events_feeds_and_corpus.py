"""Pruebas deterministas de feeds RSS/Atom, deduplicación y pipeline de eventos (Etapa 4)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import requests

from radar_dolar.news import (
    EventsConfig,
    FeedSourceConfig,
    load_curated_events,
    merge_and_deduplicate_events,
    parse_rss_or_atom_xml,
)
from radar_dolar.pipelines import (
    load_processed_events,
    run_events_ingestion_pipeline,
)

SAMPLE_FED_RSS_WITH_BOM = (
    b"\xef\xbb\xbf<?xml version='1.0' encoding='utf-8'?>"
    b"<rss version='2.0'><channel><title>FRB</title>"
    b"<item>"
    b"<title>Federal Reserve issues FOMC statement</title>"
    b"<link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20241218a.htm</link>"
    b"<pubDate>Wed, 18 Dec 2024 19:00:00 GMT</pubDate>"
    b"<description>&lt;p&gt;FOMC lowered target range by 25 bps.&lt;/p&gt;</description>"
    b"</item>"
    b"<item>"
    b"<title>Federal Reserve publishes new policy minutes</title>"
    b"<link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20261118a.htm</link>"
    b"<pubDate>Wed, 18 Nov 2026 19:00:00 GMT</pubDate>"
    b"<description>Minutes of the FOMC meeting.</description>"
    b"</item>"
    b"</channel></rss>"
)

SAMPLE_ATOM_XML = (
    b"<?xml version='1.0' encoding='utf-8'?>"
    b"<feed xmlns='http://www.w3.org/2005/Atom'>"
    b"<entry>"
    b"<title>Publicacion oficial de politica monetaria</title>"
    b"<link href='https://www.bcentral.cl/contenido/-/details/ejemplo-atom' />"
    b"<published>2026-10-15T17:00:00-03:00</published>"
    b"<summary>Resumen breve oficial.</summary>"
    b"</entry>"
    b"</feed>"
)


def test_parse_rss_with_bom_and_atom() -> None:
    now_utc = datetime(2026, 12, 8, 22, 0, tzinfo=UTC)
    fed_cfg = FeedSourceConfig(
        source_id="fed_test",
        source_name="Federal Reserve Board",
        category="fed",
        url="https://www.federalreserve.gov/feeds/press_monetary.xml",
        original_timezone="UTC",
        license_note="Dominio público EE. UU.",
        allow_excerpt=True,
    )
    rss_records = parse_rss_or_atom_xml(
        SAMPLE_FED_RSS_WITH_BOM,
        feed=fed_cfg,
        captured_at_utc=now_utc,
    )
    assert len(rss_records) == 2
    assert rss_records[0].timestamp_precision == "exact"
    assert "<p>" not in rss_records[0].excerpt

    atom_cfg = FeedSourceConfig(
        source_id="bcch_atom",
        source_name="BCCh",
        category="bcch",
        url="https://www.bcentral.cl/feed.xml",
        original_timezone="America/Santiago",
        license_note="Uso público con enlace",
        allow_excerpt=False,
    )
    atom_records = parse_rss_or_atom_xml(
        SAMPLE_ATOM_XML,
        feed=atom_cfg,
        captured_at_utc=now_utc,
    )
    assert len(atom_records) == 1
    assert atom_records[0].excerpt == ""


def test_curated_dataset_is_100_percent_valid_and_deduplicates_against_rss() -> None:
    curated, invalid = load_curated_events(Path("data/events/curated_events.jsonl"))
    assert invalid == 0
    assert len(curated) >= 20

    fed_cfg = FeedSourceConfig(
        source_id="fed_test",
        source_name="Federal Reserve Board",
        category="fed",
        url="https://www.federalreserve.gov/feeds/press_monetary.xml",
        original_timezone="UTC",
        license_note="Dominio público EE. UU.",
        allow_excerpt=True,
    )
    rss_records = parse_rss_or_atom_xml(
        SAMPLE_FED_RSS_WITH_BOM,
        feed=fed_cfg,
        captured_at_utc=datetime(2026, 12, 8, 22, 0, tzinfo=UTC),
    )

    # monetary20241218a.htm ya existe en curated_events.jsonl -> debe deduplicarse
    merged, stats = merge_and_deduplicate_events(curated, rss_records)
    assert stats.duplicates_removed == 1
    assert stats.total_final == len(curated) + 1
    assert len(merged) == stats.total_final


def test_events_pipeline_degrades_cleanly_when_feed_fails(tmp_path: Path) -> None:
    bad_session = MagicMock(spec=requests.Session)
    bad_session.get.side_effect = requests.ConnectionError("sin red")

    cfg = EventsConfig(
        curated_events_path=Path("data/events/curated_events.jsonl"),
        feeds=(
            FeedSourceConfig(
                source_id="fed_offline",
                source_name="Fed Offline",
                category="fed",
                url="https://www.federalreserve.gov/feeds/press_monetary.xml",
                license_note="Dominio público EE. UU.",
            ),
        ),
    )

    outcome = run_events_ingestion_pipeline(
        config=cfg,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        fetch_live_feeds=True,
        session=bad_session,
    )
    assert outcome.mode == "curated_only_fallback"
    assert outcome.df is not None
    assert len(outcome.df) >= 20
    assert outcome.error_detail is not None

    loaded = load_processed_events(processed_dir=tmp_path / "processed")
    assert loaded is not None
    assert len(loaded[0]) == len(outcome.df)
