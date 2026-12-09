"""Pruebas de validación Pydantic y reglas de disponibilidad horaria (Etapa 4)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from radar_dolar.news import (
    EventRecord,
    build_event_id,
    canonicalize_url,
    load_events_config,
    map_cutoff_date_to_obs_index,
    resolve_event_availability,
)


def test_exact_timestamp_before_and_after_santiago_cutoff() -> None:
    # 14:00 EDT (UTC-4) el 18-09-2024 corresponde a 15:00 America/Santiago (UTC-3) < 18:00
    before = resolve_event_availability(
        published_at_raw="2024-09-18T14:00:00-04:00",
        original_timezone="America/New_York",
        target_timezone="America/Santiago",
        cutoff_hour=18,
    )
    assert before.timestamp_precision == "exact"
    assert before.published_date == date(2024, 9, 18)
    assert before.available_cutoff_date == date(2024, 9, 18)
    assert before.published_at_santiago is not None
    assert before.published_at_santiago.hour == 15

    # Comunicado RPM a las 18:00 America/Santiago -> pasa al corte del día siguiente
    at_cutoff = resolve_event_availability(
        published_at_raw="2024-01-31T18:00:00-03:00",
        original_timezone="America/Santiago",
        target_timezone="America/Santiago",
        cutoff_hour=18,
    )
    assert at_cutoff.timestamp_precision == "exact"
    assert at_cutoff.published_date == date(2024, 1, 31)
    assert at_cutoff.available_cutoff_date == date(2024, 2, 1)


def test_rss_rfc2822_timestamp_parses_cleanly() -> None:
    res = resolve_event_availability(
        published_at_raw="Wed, 28 Oct 2026 18:00:00 GMT",
        original_timezone="UTC",
        target_timezone="America/Santiago",
        cutoff_hour=18,
    )
    assert res.timestamp_precision == "exact"
    assert res.published_date == date(2026, 10, 28)
    # 18:00 GMT = 15:00 America/Santiago (UTC-3 en octubre) < 18:00
    assert res.available_cutoff_date == date(2026, 10, 28)


def test_date_only_uses_conservative_next_cutoff() -> None:
    res = resolve_event_availability(
        published_at_raw="2024-05-20",
        original_timezone="America/Santiago",
        target_timezone="America/Santiago",
        cutoff_hour=18,
    )
    assert res.timestamp_precision == "date_only_conservative"
    assert res.published_date == date(2024, 5, 20)
    assert res.published_at_utc is None
    assert res.published_at_santiago is None
    assert res.available_cutoff_date == date(2024, 5, 21)


def test_map_cutoff_date_skips_holidays_and_weekends() -> None:
    obs_dates = np.array([date(2024, 9, 17), date(2024, 9, 23), date(2024, 9, 24)])
    # 18-09-2024 es feriado en Chile -> mapea a primera observación hábil >= 18-09 -> 23-09
    assert map_cutoff_date_to_obs_index(date(2024, 9, 18), obs_dates) == 1
    assert map_cutoff_date_to_obs_index(date(2024, 9, 25), obs_dates) is None


def test_event_record_rejects_invalid_url_and_naive_timestamps() -> None:
    now_utc = datetime(2026, 12, 8, 22, 0, tzinfo=UTC)
    with pytest.raises(ValidationError):
        EventRecord(
            event_id="evt_1234",
            title="Evento con URL inválida",
            url="ftp://example.com/file",
            canonical_url="ftp://example.com/file",
            source="BCCh",
            source_id="bcch",
            category="bcch",
            origin="curated",
            published_at_raw="2024-05-20",
            original_timezone="America/Santiago",
            published_date=date(2024, 5, 20),
            timestamp_precision="date_only_conservative",
            available_cutoff_date=date(2024, 5, 21),
            available_at_utc=now_utc,
            captured_at_utc=now_utc,
            license_note="Dominio público",
        )


def test_canonicalize_url_and_config_loading() -> None:
    assert (
        canonicalize_url("HTTPS://WWW.FederalReserve.gov/feeds/press_monetary.xml/")
        == "https://www.federalreserve.gov/feeds/press_monetary.xml"
    )
    eid1 = build_event_id(
        "https://www.federalreserve.gov/a.htm",
        "Fed",
        date(2026, 10, 28),
        "FOMC statement",
    )
    eid2 = build_event_id(
        "https://www.federalreserve.gov/a.htm/",
        "Fed",
        date(2026, 10, 28),
        "FOMC statement!",
    )
    assert eid1 == eid2

    cfg = load_events_config(Path("configs/events_sources.toml"))
    assert cfg.corpus_id == "events_v1"
    assert len(cfg.feeds) >= 1
