"""Cliente para la API estadística REST del Banco Central de Chile (BCCh).

Soporta autenticación por token (``BCCH_TOKEN``, recomendado) o por usuario y
contraseña heredados (``BCCH_USER`` y ``BCCH_PASSWORD``), siempre desde entorno
o secretos del hosting.

Incluye respaldo mediante snapshots inmutables en JSON para mantener la app
operativa cuando la API falla, marcando explícitamente los datos como
desactualizados.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from radar_dolar.config import BCCH_USD_OBSERVADO_SERIES_ID, DEFAULT_TIMEZONE

BCCH_ENDPOINT = "https://si3.bcentral.cl/SieteRestWS/SieteRestWS.ashx"
BCCH_SOURCE_NAME = "Banco Central de Chile (BCCh) — Dólar observado"
DEFAULT_SNAPSHOT_DIR = Path("data/raw/bcch")


class BCChAPIError(RuntimeError):
    """Error controlado al consultar o validar datos de la API del BCCh."""


@dataclass(frozen=True)
class BCChCredentials:
    """Credenciales para la API REST del BCCh sin exponer secretos en repr."""

    token: str | None = None
    user: str | None = None
    password: str | None = None

    def __repr__(self) -> str:
        mode = self.auth_mode or "none"
        return f"BCChCredentials(auth_mode={mode!r})"

    @property
    def auth_mode(self) -> Literal["token", "user_pass"] | None:
        if self.token and self.token.strip():
            return "token"
        if self.user and self.user.strip() and self.password and self.password.strip():
            return "user_pass"
        return None

    @property
    def is_configured(self) -> bool:
        return self.auth_mode is not None

    def to_query_params(self) -> dict[str, str]:
        if self.auth_mode == "token" and self.token is not None:
            return {"token": self.token.strip()}
        if self.auth_mode == "user_pass" and self.user is not None and self.password is not None:
            return {"user": self.user.strip(), "pass": self.password.strip()}
        msg = "No hay credenciales válidas del BCCh configuradas."
        raise BCChAPIError(msg)

    @classmethod
    def from_mapping(cls, source: Mapping[str, Any] | None = None) -> BCChCredentials:
        """Lee credenciales desde un diccionario (por ejemplo, st.secrets o os.environ)."""
        data = os.environ if source is None else source
        return cls(
            token=_clean_secret(data.get("BCCH_TOKEN")),
            user=_clean_secret(data.get("BCCH_USER")),
            password=_clean_secret(data.get("BCCH_PASSWORD")),
        )


@dataclass(frozen=True)
class RateObservation:
    """Observación validada de tipo de cambio CLP/USD."""

    series_id: str
    observation_date: date
    value_clp: float
    retrieved_at_utc: datetime
    timezone: str = DEFAULT_TIMEZONE
    unit: str = "CLP/USD"
    source: str = BCCH_SOURCE_NAME
    is_stale: bool = False
    status_note: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.value_clp) or self.value_clp <= 0:
            msg = f"value_clp debe ser positivo y finito, recibido: {self.value_clp}"
            raise ValueError(msg)
        if self.retrieved_at_utc.tzinfo is None:
            msg = "retrieved_at_utc debe incluir zona horaria explícita."
            raise ValueError(msg)
        ZoneInfo(self.timezone)

    @property
    def retrieved_at_local(self) -> datetime:
        """Fecha/hora de consulta convertida a la zona horaria configurada."""
        return self.retrieved_at_utc.astimezone(ZoneInfo(self.timezone))

    def to_snapshot_dict(self) -> dict[str, Any]:
        """Serializa la observación a un diccionario JSON auditable."""
        return {
            "schema_version": 1,
            "series_id": self.series_id,
            "observation_date": self.observation_date.isoformat(),
            "value_clp": self.value_clp,
            "unit": self.unit,
            "source": self.source,
            "timezone": self.timezone,
            "retrieved_at_utc": self.retrieved_at_utc.astimezone(UTC).isoformat(),
            "retrieved_at_santiago": self.retrieved_at_local.isoformat(),
        }

    @classmethod
    def from_snapshot_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        is_stale: bool = True,
        status_note: str = "",
    ) -> RateObservation:
        """Reconstruye y valida una observación desde un snapshot JSON."""
        try:
            series_id = str(payload["series_id"]).strip()
            obs_date = date.fromisoformat(str(payload["observation_date"]))
            value = float(payload["value_clp"])
            retrieved_utc = datetime.fromisoformat(str(payload["retrieved_at_utc"])).astimezone(UTC)
            timezone = str(payload.get("timezone", DEFAULT_TIMEZONE))
            unit = str(payload.get("unit", "CLP/USD"))
            source = str(payload.get("source", BCCH_SOURCE_NAME))
        except (KeyError, TypeError, ValueError) as exc:
            msg = f"Snapshot inválido o incompleto: {exc}"
            raise ValueError(msg) from exc

        if not series_id:
            msg = "series_id vacío en snapshot."
            raise ValueError(msg)

        return cls(
            series_id=series_id,
            observation_date=obs_date,
            value_clp=value,
            retrieved_at_utc=retrieved_utc,
            timezone=timezone,
            unit=unit,
            source=source,
            is_stale=is_stale,
            status_note=status_note,
        )


@dataclass(frozen=True)
class FetchOutcome:
    """Resultado explícito de la carga de datos para la UI y pipelines."""

    observation: RateObservation | None
    mode: Literal["live", "snapshot_fallback", "manual_only"]
    message: str
    error_detail: str | None = None


def _clean_secret(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_bcch_date(raw_date: str) -> date:
    text = raw_date.strip()
    for fmt in ("%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    msg = f"Formato de fecha BCCh no reconocido: {raw_date!r}"
    raise BCChAPIError(msg)


def _parse_positive_float(raw_value: Any) -> float | None:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "null", "none"}:
        return None
    try:
        numeric = float(text.replace(",", "."))
    except ValueError:
        return None
    if not math.isfinite(numeric) or numeric <= 0:
        return None
    return numeric


class BCChClient:
    """Cliente HTTP para obtener series diarias desde la API REST del BCCh."""

    def __init__(
        self,
        credentials: BCChCredentials,
        *,
        endpoint: str = BCCH_ENDPOINT,
        timeout_seconds: float = 10.0,
        session: requests.Session | None = None,
    ) -> None:
        self.credentials = credentials
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()

    def fetch_latest_observation(
        self,
        series_id: str = BCCH_USD_OBSERVADO_SERIES_ID,
        *,
        lookback_days: int = 14,
        as_of_utc: datetime | None = None,
        timezone: str = DEFAULT_TIMEZONE,
    ) -> RateObservation:
        """Consulta una ventana reciente y retorna la última observación válida."""
        now_utc = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
        local_today = now_utc.astimezone(ZoneInfo(timezone)).date()
        first_date = local_today - timedelta(days=max(1, lookback_days))

        params = {
            **self.credentials.to_query_params(),
            "function": "GetSeries",
            "timeseries": series_id,
            "firstdate": first_date.isoformat(),
            "lastdate": local_today.isoformat(),
        }

        try:
            response = self._session.get(
                self.endpoint,
                params=params,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            msg = "Tiempo de espera agotado al consultar la API del BCCh."
            raise BCChAPIError(msg) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "desconocido"
            msg = f"La API del BCCh respondió con error HTTP {status}."
            raise BCChAPIError(msg) from exc
        except requests.RequestException as exc:
            msg = "No se pudo establecer conexión con la API del BCCh."
            raise BCChAPIError(msg) from exc

        try:
            payload = response.json()
        except ValueError as exc:
            msg = "La respuesta de la API del BCCh no es JSON válido."
            raise BCChAPIError(msg) from exc

        return parse_bcch_latest_observation(
            payload,
            series_id=series_id,
            retrieved_at_utc=now_utc,
            timezone=timezone,
        )

    def fetch_series_history(
        self,
        series_id: str = BCCH_USD_OBSERVADO_SERIES_ID,
        *,
        start_date: date = date(2015, 1, 1),
        end_date: date | None = None,
        as_of_utc: datetime | None = None,
        timezone: str = DEFAULT_TIMEZONE,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Consulta el rango histórico completo y retorna observaciones crudas + payload."""
        now_utc = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
        local_end = end_date or now_utc.astimezone(ZoneInfo(timezone)).date()
        if start_date > local_end:
            msg = f"start_date ({start_date}) no puede ser posterior a end_date ({local_end})."
            raise ValueError(msg)

        params = {
            **self.credentials.to_query_params(),
            "function": "GetSeries",
            "timeseries": series_id,
            "firstdate": start_date.isoformat(),
            "lastdate": local_end.isoformat(),
        }

        try:
            response = self._session.get(
                self.endpoint,
                params=params,
                timeout=max(self.timeout_seconds, 20.0),
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            msg = "Tiempo de espera agotado al consultar historia en la API del BCCh."
            raise BCChAPIError(msg) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "desconocido"
            msg = f"La API del BCCh respondió con error HTTP {status} al pedir historia."
            raise BCChAPIError(msg) from exc
        except requests.RequestException as exc:
            msg = "No se pudo establecer conexión con la API del BCCh."
            raise BCChAPIError(msg) from exc

        try:
            payload = response.json()
        except ValueError as exc:
            msg = "La respuesta histórica de la API del BCCh no es JSON válido."
            raise BCChAPIError(msg) from exc

        raw_df = parse_bcch_series_history(payload, series_id=series_id)
        return raw_df, payload


def parse_bcch_series_history(
    payload: Mapping[str, Any],
    *,
    series_id: str,
) -> pd.DataFrame:
    """Extrae la tabla cruda de observaciones (incluyendo statusCode) desde JSON del BCCh."""
    codigo = payload.get("Codigo")
    if codigo not in (0, "0", None):
        descripcion = str(payload.get("Descripcion") or "Error reportado por la API del BCCh.")
        msg = f"Error BCCh (código {codigo}): {descripcion}"
        raise BCChAPIError(msg)

    series = payload.get("Series")
    if not isinstance(series, Mapping):
        msg = "La respuesta del BCCh no contiene el bloque 'Series'."
        raise BCChAPIError(msg)

    raw_obs = series.get("Obs")
    if not isinstance(raw_obs, list) or not raw_obs:
        msg = f"La API del BCCh no devolvió observaciones para {series_id}."
        raise BCChAPIError(msg)

    rows = [
        {
            "indexDateString": item.get("indexDateString"),
            "value": item.get("value"),
            "status_code": item.get("statusCode", ""),
        }
        for item in raw_obs
        if isinstance(item, Mapping)
    ]
    return pd.DataFrame(rows)


def parse_bcch_latest_observation(
    payload: Mapping[str, Any],
    *,
    series_id: str,
    retrieved_at_utc: datetime,
    timezone: str = DEFAULT_TIMEZONE,
) -> RateObservation:
    """Valida el JSON de respuesta del BCCh y extrae la observación más reciente."""
    codigo = payload.get("Codigo")
    if codigo not in (0, "0", None):
        descripcion = str(payload.get("Descripcion") or "Error reportado por la API del BCCh.")
        msg = f"Error BCCh (código {codigo}): {descripcion}"
        raise BCChAPIError(msg)

    series = payload.get("Series")
    if not isinstance(series, Mapping):
        msg = "La respuesta del BCCh no contiene el bloque 'Series'."
        raise BCChAPIError(msg)

    raw_obs = series.get("Obs")
    if not isinstance(raw_obs, list) or not raw_obs:
        msg = f"La API del BCCh no devolvió observaciones para {series_id}."
        raise BCChAPIError(msg)

    valid_points: list[tuple[date, float]] = []
    for item in raw_obs:
        if not isinstance(item, Mapping):
            continue
        status_code = str(item.get("statusCode", "")).strip().upper()
        if status_code != "OK":
            continue
        raw_date = item.get("indexDateString")
        if not isinstance(raw_date, str):
            continue
        value = _parse_positive_float(item.get("value"))
        if value is None:
            continue
        obs_date = _parse_bcch_date(raw_date)
        valid_points.append((obs_date, value))

    if not valid_points:
        msg = f"No se encontraron observaciones válidas (statusCode='OK') para {series_id}."
        raise BCChAPIError(msg)

    latest_date, latest_value = max(valid_points, key=lambda pair: pair[0])
    return RateObservation(
        series_id=series_id,
        observation_date=latest_date,
        value_clp=latest_value,
        retrieved_at_utc=retrieved_at_utc.astimezone(UTC),
        timezone=timezone,
        is_stale=False,
        status_note="Dato obtenido directamente desde la API estadística del BCCh.",
    )


def save_snapshot(
    observation: RateObservation,
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
) -> Path:
    """Guarda un snapshot JSON inmutable sin sobrescribir capturas anteriores."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    safe_series = observation.series_id.replace(".", "_")
    stamp = observation.retrieved_at_utc.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    target = snapshot_dir / f"bcch_{safe_series}_{stamp}.json"

    counter = 1
    while target.exists():
        target = snapshot_dir / f"bcch_{safe_series}_{stamp}_{counter}.json"
        counter += 1

    target.write_text(
        json.dumps(observation.to_snapshot_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def load_latest_snapshot(
    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID,
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
) -> RateObservation | None:
    """Carga el snapshot validado más reciente para la serie indicada."""
    if not snapshot_dir.exists():
        return None

    safe_series = series_id.replace(".", "_")
    candidates = sorted(snapshot_dir.glob(f"bcch_{safe_series}_*.json"), reverse=True)
    valid_snapshots: list[RateObservation] = []

    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            obs = RateObservation.from_snapshot_dict(
                payload,
                is_stale=True,
                status_note=f"Snapshot local validado ({path.name}).",
            )
            if obs.series_id == series_id:
                valid_snapshots.append(obs)
        except (OSError, ValueError, json.JSONDecodeError):
            continue

    if not valid_snapshots:
        return None

    return max(valid_snapshots, key=lambda obs: (obs.observation_date, obs.retrieved_at_utc))


def get_latest_usd_clp_with_fallback(
    credentials: BCChCredentials | None = None,
    *,
    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID,
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    client: BCChClient | None = None,
) -> FetchOutcome:
    """Obtiene el último USD/CLP del BCCh con degradación controlada a snapshot o modo manual."""
    creds = credentials if credentials is not None else BCChCredentials.from_mapping()

    if creds.is_configured:
        active_client = client or BCChClient(creds)
        try:
            observation = active_client.fetch_latest_observation(
                series_id=series_id,
                timezone=timezone,
            )
            # En entornos de solo lectura, la app sigue mostrando el dato vivo.
            with contextlib.suppress(OSError):
                save_snapshot(observation, snapshot_dir=snapshot_dir)
            return FetchOutcome(
                observation=observation,
                mode="live",
                message="Dato actualizado desde la API del Banco Central de Chile.",
            )
        except BCChAPIError as exc:
            snapshot = load_latest_snapshot(series_id=series_id, snapshot_dir=snapshot_dir)
            if snapshot is not None:
                return FetchOutcome(
                    observation=snapshot,
                    mode="snapshot_fallback",
                    message=(
                        "No se pudo actualizar desde la API del BCCh. Se muestra el último "
                        "snapshot validado (desactualizado); puedes editar la tasa manualmente."
                    ),
                    error_detail=str(exc),
                )
            return FetchOutcome(
                observation=None,
                mode="manual_only",
                message=(
                    "No se pudo consultar la API del BCCh y no existe un snapshot previo. "
                    "El simulador sigue operativo en modo manual."
                ),
                error_detail=str(exc),
            )

    snapshot = load_latest_snapshot(series_id=series_id, snapshot_dir=snapshot_dir)
    if snapshot is not None:
        return FetchOutcome(
            observation=snapshot,
            mode="snapshot_fallback",
            message=(
                "Credenciales de la API BCCh no configuradas en este entorno. Se muestra el "
                "último snapshot validado (desactualizado); puedes editar la tasa manualmente."
            ),
        )

    return FetchOutcome(
        observation=None,
        mode="manual_only",
        message=(
            "Credenciales de la API BCCh no configuradas. El simulador está operativo en "
            "modo manual con valores ilustrativos editables."
        ),
    )
