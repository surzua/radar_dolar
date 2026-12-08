"""Pruebas unitarias para el cliente BCCh, snapshots y fallback."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
import requests

from radar_dolar.config import BCCH_USD_OBSERVADO_SERIES_ID
from radar_dolar.ingestion import (
    BCChAPIError,
    BCChClient,
    BCChCredentials,
    RateObservation,
    get_latest_usd_clp_with_fallback,
    load_latest_snapshot,
    save_snapshot,
)


class _StubResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.HTTPError(response=response)

    def json(self) -> dict[str, Any]:
        return self._payload


class _StubSession:
    def __init__(self, response: _StubResponse | Exception) -> None:
        self._response = response
        self.last_params: dict[str, str] | None = None

    def get(self, url: str, *, params: dict[str, str], timeout: float) -> _StubResponse:
        self.last_params = params
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _sample_bcch_payload() -> dict[str, Any]:
    return {
        "Codigo": 0,
        "Descripcion": "Success",
        "Series": {
            "descripEsp": "Tipo de cambio del dólar observado diario",
            "seriesId": BCCH_USD_OBSERVADO_SERIES_ID,
            "Obs": [
                {"indexDateString": "04-12-2026", "value": "981.25", "statusCode": "OK"},
                {"indexDateString": "05-12-2026", "value": "NaN", "statusCode": "ND"},
                {"indexDateString": "07-12-2026", "value": "986.40", "statusCode": "OK"},
                {"indexDateString": "08-12-2026", "value": "NaN", "statusCode": "ND"},
            ],
        },
    }


def test_credentials_supports_token_and_masks_repr() -> None:
    creds = BCChCredentials(token="super-secret-token")
    assert creds.is_configured is True
    assert creds.auth_mode == "token"
    assert creds.to_query_params() == {"token": "super-secret-token"}
    assert "super-secret-token" not in repr(creds)


def test_credentials_supports_legacy_user_pass() -> None:
    creds = BCChCredentials.from_mapping(
        {"BCCH_USER": "demo@example.com", "BCCH_PASSWORD": "secret"}
    )
    assert creds.auth_mode == "user_pass"
    assert creds.to_query_params() == {"user": "demo@example.com", "pass": "secret"}
    assert "secret" not in repr(creds)


def test_bcch_client_fetches_latest_valid_observation_ignoring_holidays() -> None:
    session = _StubSession(_StubResponse(_sample_bcch_payload()))
    client = BCChClient(BCChCredentials(token="tok-123"), session=session)  # type: ignore[arg-type]

    obs = client.fetch_latest_observation(
        as_of_utc=datetime(2026, 12, 8, 21, 0, tzinfo=UTC),
    )

    assert obs.series_id == BCCH_USD_OBSERVADO_SERIES_ID
    assert obs.observation_date == date(2026, 12, 7)
    assert obs.value_clp == pytest.approx(986.40)
    assert obs.is_stale is False
    assert obs.retrieved_at_local.tzinfo is not None
    assert session.last_params is not None
    assert session.last_params["function"] == "GetSeries"
    assert session.last_params["timeseries"] == BCCH_USD_OBSERVADO_SERIES_ID
    assert session.last_params["token"] == "tok-123"


def test_bcch_client_handles_api_error_without_leaking_credentials() -> None:
    secret_token = "ultra-secret-token-xyz"
    session = _StubSession(
        requests.ConnectionError(f"Failed for https://si3.bcentral.cl/?token={secret_token}")
    )
    client = BCChClient(BCChCredentials(token=secret_token), session=session)  # type: ignore[arg-type]

    with pytest.raises(BCChAPIError) as exc_info:
        client.fetch_latest_observation()

    assert secret_token not in str(exc_info.value)


def test_bcch_client_rejects_nonzero_bcch_code() -> None:
    session = _StubSession(_StubResponse({"Codigo": -1, "Descripcion": "Invalid credentials"}))
    client = BCChClient(BCChCredentials(token="tok"), session=session)  # type: ignore[arg-type]

    with pytest.raises(BCChAPIError, match="código -1"):
        client.fetch_latest_observation()


def test_snapshots_are_immutable_and_loader_ignores_corrupted_files(tmp_path: Path) -> None:
    first = RateObservation(
        series_id=BCCH_USD_OBSERVADO_SERIES_ID,
        observation_date=date(2026, 12, 4),
        value_clp=981.25,
        retrieved_at_utc=datetime(2026, 12, 4, 22, 0, tzinfo=UTC),
    )
    second = RateObservation(
        series_id=BCCH_USD_OBSERVADO_SERIES_ID,
        observation_date=date(2026, 12, 7),
        value_clp=986.40,
        retrieved_at_utc=datetime(2026, 12, 7, 22, 0, tzinfo=UTC),
    )

    path1 = save_snapshot(first, snapshot_dir=tmp_path)
    path1_dup = save_snapshot(first, snapshot_dir=tmp_path)
    path2 = save_snapshot(second, snapshot_dir=tmp_path)
    (tmp_path / "bcch_F073_TCO_PRE_Z_D_99999999T000000Z.json").write_text(
        "{not valid json", encoding="utf-8"
    )

    assert path1 != path1_dup
    assert path1.exists() and path1_dup.exists() and path2.exists()

    latest = load_latest_snapshot(snapshot_dir=tmp_path)
    assert latest is not None
    assert latest.observation_date == date(2026, 12, 7)
    assert latest.value_clp == pytest.approx(986.40)
    assert latest.is_stale is True


def test_fallback_flow_live_then_stale_snapshot_then_manual(tmp_path: Path) -> None:
    # 1. Sin credenciales y sin snapshots -> manual_only
    manual = get_latest_usd_clp_with_fallback(
        credentials=BCChCredentials(),
        snapshot_dir=tmp_path,
    )
    assert manual.mode == "manual_only"
    assert manual.observation is None

    # 2. Live exitoso guarda snapshot
    ok_client = BCChClient(
        BCChCredentials(token="tok"),
        session=_StubSession(_StubResponse(_sample_bcch_payload())),  # type: ignore[arg-type]
    )
    live = get_latest_usd_clp_with_fallback(
        credentials=BCChCredentials(token="tok"),
        snapshot_dir=tmp_path,
        client=ok_client,
    )
    assert live.mode == "live"
    assert live.observation is not None
    assert live.observation.is_stale is False

    # 3. Falla la API -> cae a snapshot validado marcado como desactualizado
    failing_client = BCChClient(
        BCChCredentials(token="tok"),
        session=_StubSession(requests.Timeout("timeout")),  # type: ignore[arg-type]
    )
    fallback = get_latest_usd_clp_with_fallback(
        credentials=BCChCredentials(token="tok"),
        snapshot_dir=tmp_path,
        client=failing_client,
    )
    assert fallback.mode == "snapshot_fallback"
    assert fallback.observation is not None
    assert fallback.observation.is_stale is True
    assert fallback.observation.value_clp == pytest.approx(986.40)
    assert "desactualizado" in fallback.message.lower()
