"""Reglas de conversión horaria y disponibilidad conservadora de eventos (Etapa 4).

Reglas implementadas según la sección 8 del roadmap:
- Con hora y zona horaria confirmadas (``exact``): se convierte a ``America/Santiago``;
  si el evento ocurre estrictamente antes del corte (``cutoff_hour:00``), queda disponible
  en ese mismo día calendario; en caso contrario, pasa al día calendario siguiente.
- Solo fecha sin hora verificada (``date_only_conservative``): se ubica de forma
  conservadora **después** del corte de su fecha, pasando al siguiente corte calendario
  (``published_date + 1 día``) para impedir filtración intradía.
- Al cruzar con la serie BCCh (``F073.TCO.PRE.Z.D``), cada ``available_cutoff_date`` se
  asocia a la primera observación hábil ``observation_date >= available_cutoff_date``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import numpy as np

from radar_dolar.config import DEFAULT_CUTOFF_HOUR, DEFAULT_TIMEZONE
from radar_dolar.news.schema import TimestampPrecision


@dataclass(frozen=True)
class ResolvedAvailability:
    """Resultado normalizado de fecha/hora original y disponibilidad al corte."""

    published_date: date
    published_at_utc: datetime | None
    published_at_santiago: datetime | None
    timestamp_precision: TimestampPrecision
    available_cutoff_date: date
    available_at_utc: datetime


def _parse_datetime_string(raw_value: str, original_timezone: str) -> tuple[datetime | None, date]:
    """Parsea ISO-8601 o RFC-2822 (RSS). Retorna ``(dt_aware_or_none, published_date)``."""
    text = raw_value.strip()
    tz = ZoneInfo(original_timezone)

    # Caso 1: solo fecha YYYY-MM-DD (sin hora)
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return None, date.fromisoformat(text)

    # Caso 2: ISO-8601 con hora
    try:
        iso_text = text.replace("Z", "+00:00") if text.endswith("Z") else text
        dt = datetime.fromisoformat(iso_text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        return dt, dt.astimezone(tz).date()
    except ValueError:
        pass

    # Caso 3: RFC-2822 estándar en feeds RSS (ej. "Wed, 28 Oct 2026 18:00:00 GMT")
    try:
        dt_rss = parsedate_to_datetime(text)
        if dt_rss.tzinfo is None:
            dt_rss = dt_rss.replace(tzinfo=tz)
        return dt_rss, dt_rss.astimezone(tz).date()
    except (TypeError, ValueError) as exc:
        msg = f"No se pudo interpretar la fecha/hora del evento: {raw_value!r}"
        raise ValueError(msg) from exc


def resolve_event_availability(
    *,
    published_at_raw: str,
    original_timezone: str,
    declared_precision: TimestampPrecision | None = None,
    target_timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
) -> ResolvedAvailability:
    """Convierte la fecha/hora original al corte ``America/Santiago`` con regla conservadora."""
    target_tz = ZoneInfo(target_timezone)
    parsed_dt, raw_date = _parse_datetime_string(published_at_raw, original_timezone)

    if parsed_dt is None or declared_precision == "date_only_conservative":
        # Regla conservadora: sin hora confirmada -> disponible solo tras el siguiente corte
        cutoff_date = raw_date + timedelta(days=1)
        available_local = datetime.combine(cutoff_date, time(cutoff_hour, 0), tzinfo=target_tz)
        return ResolvedAvailability(
            published_date=raw_date,
            published_at_utc=None,
            published_at_santiago=None,
            timestamp_precision="date_only_conservative",
            available_cutoff_date=cutoff_date,
            available_at_utc=available_local.astimezone(UTC),
        )

    dt_utc = parsed_dt.astimezone(UTC)
    dt_santiago = parsed_dt.astimezone(target_tz)
    santiago_date = dt_santiago.date()
    same_day_cutoff = datetime.combine(santiago_date, time(cutoff_hour, 0), tzinfo=target_tz)

    if dt_santiago < same_day_cutoff:
        cutoff_date = santiago_date
        available_local = same_day_cutoff
    else:
        cutoff_date = santiago_date + timedelta(days=1)
        available_local = datetime.combine(cutoff_date, time(cutoff_hour, 0), tzinfo=target_tz)

    return ResolvedAvailability(
        published_date=santiago_date,
        published_at_utc=dt_utc,
        published_at_santiago=dt_santiago,
        timestamp_precision="exact",
        available_cutoff_date=cutoff_date,
        available_at_utc=available_local.astimezone(UTC),
    )


def map_cutoff_date_to_obs_index(
    available_cutoff_date: date,
    obs_dates: np.ndarray,
) -> int | None:
    """Mapea ``available_cutoff_date`` a la primera observación hábil BCCh ``>= corte``."""
    if obs_dates.size == 0:
        return None
    idx = int(np.searchsorted(obs_dates, available_cutoff_date, side="left"))
    if idx >= obs_dates.size:
        return None
    return idx
