"""Pruebas de idempotencia y respaldo para el pipeline histórico del BCCh."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import requests

from radar_dolar.config import BCCH_USD_OBSERVADO_SERIES_ID
from radar_dolar.ingestion import BCChClient, BCChCredentials
from radar_dolar.pipelines import (
    get_usd_clp_history_with_fallback,
    load_processed_history,
    run_bcch_history_pipeline,
)


class _StubResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class _StubSession:
    def __init__(self, response: _StubResponse | Exception) -> None:
        self._response = response

    def get(self, url: str, *, params: dict[str, str], timeout: float) -> _StubResponse:
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _history_payload(obs: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "Codigo": 0,
        "Descripcion": "Success",
        "Series": {
            "seriesId": BCCH_USD_OBSERVADO_SERIES_ID,
            "Obs": obs,
        },
    }


def test_pipeline_is_idempotent_and_preserves_raw_snapshots(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    creds = BCChCredentials(token="tok-test")

    obs_day1 = [
        {"indexDateString": "04-12-2026", "value": "981.25", "statusCode": "OK"},
        {"indexDateString": "05-12-2026", "value": "NaN", "statusCode": "ND"},
        {"indexDateString": "07-12-2026", "value": "1035.90", "statusCode": "OK"},
    ]
    client1 = BCChClient(creds, session=_StubSession(_StubResponse(_history_payload(obs_day1))))  # type: ignore[arg-type]

    df1, meta1, report1 = run_bcch_history_pipeline(
        credentials=creds,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        client=client1,
        as_of_utc=datetime(2026, 12, 8, 21, 0, tzinfo=UTC),
    )

    # Re-ejecutar con el mismo dato más una observación nueva no duplica fechas.
    obs_day2 = [
        *obs_day1,
        {"indexDateString": "08-12-2026", "value": "1040.00", "statusCode": "OK"},
    ]
    client2 = BCChClient(creds, session=_StubSession(_StubResponse(_history_payload(obs_day2))))  # type: ignore[arg-type]

    df2, meta2, _ = run_bcch_history_pipeline(
        credentials=creds,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        client=client2,
        as_of_utc=datetime(2026, 12, 9, 21, 0, tzinfo=UTC),
    )

    assert report1.passed is True
    assert len(df1) == 2
    assert len(df2) == 3
    assert df2["observation_date"].tolist() == [
        date(2026, 12, 4),
        date(2026, 12, 7),
        date(2026, 12, 8),
    ]
    # Ambos snapshots crudos se preservan sin sobrescribirse.
    assert len(list(raw_dir.glob("history_*.json"))) == 2
    assert meta1["total_observations"] == 2
    assert meta2["total_observations"] == 3

    loaded = load_processed_history(processed_dir=processed_dir)
    assert loaded is not None
    assert len(loaded[0]) == 3


def test_history_fallback_uses_processed_parquet_when_api_fails(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    creds = BCChCredentials(token="tok-test")

    obs = [
        {"indexDateString": "04-12-2026", "value": "981.25", "statusCode": "OK"},
        {"indexDateString": "07-12-2026", "value": "1035.90", "statusCode": "OK"},
    ]
    ok_client = BCChClient(creds, session=_StubSession(_StubResponse(_history_payload(obs))))  # type: ignore[arg-type]
    live = get_usd_clp_history_with_fallback(
        credentials=creds,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        client=ok_client,
    )
    assert live.mode == "live"
    assert live.df is not None and len(live.df) == 2

    failing_client = BCChClient(creds, session=_StubSession(requests.Timeout("timeout")))  # type: ignore[arg-type]
    fallback = get_usd_clp_history_with_fallback(
        credentials=creds,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        client=failing_client,
    )
    assert fallback.mode == "processed_fallback"
    assert fallback.df is not None and len(fallback.df) == 2
    assert "desactualizada" in fallback.message.lower()
