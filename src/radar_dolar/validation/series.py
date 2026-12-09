"""Validación de esquema, fechas únicas, lagunas y normalización de series.

Implementa el contrato definido en la sección 14 del roadmap:
``series_id, observation_date, value, unit, source, available_at, retrieved_at, version``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from radar_dolar.config import DEFAULT_CUTOFF_HOUR, DEFAULT_TIMEZONE

NORMALIZED_COLUMNS: tuple[str, ...] = (
    "series_id",
    "observation_date",
    "value",
    "unit",
    "source",
    "available_at",
    "retrieved_at",
    "version",
)


@dataclass(frozen=True)
class ValidationReport:
    """Resumen auditable de calidad de datos de una ingesta."""

    series_id: str
    total_input_rows: int
    valid_rows: int
    quarantined_rows: int
    duplicate_dates_removed: int
    invalid_value_rows: int
    non_ok_status_rows: int
    missing_weekdays_count: int
    missing_weekdays_sample: tuple[str, ...]
    anomalous_jump_dates: tuple[str, ...]
    min_date: str | None
    max_date: str | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_missing_weekdays(
    observation_dates: pd.Series | list[date],
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[date]:
    """Identifica días hábiles de calendario (lunes a viernes) sin observación."""
    dates = sorted({pd.Timestamp(d).date() for d in observation_dates})
    if not dates:
        return []

    first = start_date or dates[0]
    last = end_date or dates[-1]
    if first > last:
        return []

    observed_set = set(dates)
    weekdays = pd.bdate_range(start=first, end=last).date
    return [day for day in weekdays if day not in observed_set]


def _parse_date_safe(raw: Any) -> date | None:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    text = str(raw).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _parse_positive_float_safe(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        numeric = float(raw)
        return numeric if math.isfinite(numeric) and numeric > 0 else None
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "null", "none"}:
        return None
    try:
        numeric = float(text.replace(",", "."))
    except ValueError:
        return None
    return numeric if math.isfinite(numeric) and numeric > 0 else None


def validate_and_normalize_series(
    raw_df: pd.DataFrame,
    *,
    series_id: str,
    source: str,
    retrieved_at_utc: datetime,
    version: str,
    unit: str = "CLP/USD",
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
    max_daily_jump_pct: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame, ValidationReport]:
    """Valida observaciones crudas, separa cuarentena y produce la tabla normalizada.

    Columnas esperadas en ``raw_df``: ``observation_date`` (o ``indexDateString``),
    ``value`` y opcionalmente ``status_code`` (si está presente, solo ``OK`` entra a
    la serie válida).
    """
    tz = ZoneInfo(timezone)
    retrieved_iso = retrieved_at_utc.astimezone(UTC).isoformat()

    total_rows = len(raw_df)
    valid_records: list[dict[str, Any]] = []
    quarantine_records: list[dict[str, Any]] = []
    invalid_value_rows = 0
    non_ok_status_rows = 0

    for row_idx, row in raw_df.iterrows():
        raw_status = row.get("status_code") if "status_code" in raw_df.columns else "OK"
        status_str = str(raw_status).strip().upper() if raw_status is not None else ""
        if "status_code" in raw_df.columns and status_str != "OK":
            non_ok_status_rows += 1
            continue

        raw_date = (
            row.get("observation_date")
            if "observation_date" in raw_df.columns
            else row.get("indexDateString")
        )
        parsed_date = _parse_date_safe(raw_date)
        if parsed_date is None:
            quarantine_records.append(
                {
                    "row_index": row_idx,
                    "raw_date": str(raw_date),
                    "raw_value": str(row.get("value")),
                    "quarantine_reason": "invalid_date",
                }
            )
            continue

        parsed_value = _parse_positive_float_safe(row.get("value"))
        if parsed_value is None:
            invalid_value_rows += 1
            quarantine_records.append(
                {
                    "row_index": row_idx,
                    "raw_date": parsed_date.isoformat(),
                    "raw_value": str(row.get("value")),
                    "quarantine_reason": "non_positive_or_missing_value",
                }
            )
            continue

        available_local = datetime.combine(parsed_date, time(hour=cutoff_hour), tzinfo=tz)
        valid_records.append(
            {
                "series_id": series_id,
                "observation_date": parsed_date,
                "value": parsed_value,
                "unit": unit,
                "source": source,
                "available_at": available_local.astimezone(UTC).isoformat(),
                "retrieved_at": retrieved_iso,
                "version": version,
            }
        )

    if not valid_records:
        empty_valid = pd.DataFrame(columns=list(NORMALIZED_COLUMNS))
        quarantine_df = pd.DataFrame(quarantine_records)
        report = ValidationReport(
            series_id=series_id,
            total_input_rows=total_rows,
            valid_rows=0,
            quarantined_rows=len(quarantine_records),
            duplicate_dates_removed=0,
            invalid_value_rows=invalid_value_rows,
            non_ok_status_rows=non_ok_status_rows,
            missing_weekdays_count=0,
            missing_weekdays_sample=(),
            anomalous_jump_dates=(),
            min_date=None,
            max_date=None,
            passed=False,
        )
        return empty_valid, quarantine_df, report

    df = pd.DataFrame(valid_records)

    dup_mask = df.duplicated(subset=["observation_date"], keep="last")
    duplicate_dates_removed = int(dup_mask.sum())
    if duplicate_dates_removed > 0:
        for _, dup_row in df.loc[dup_mask].iterrows():
            quarantine_records.append(
                {
                    "row_index": -1,
                    "raw_date": dup_row["observation_date"].isoformat(),
                    "raw_value": str(dup_row["value"]),
                    "quarantine_reason": "duplicate_observation_date",
                }
            )
        df = df.loc[~dup_mask].copy()

    df = df.sort_values("observation_date", ascending=True).reset_index(drop=True)
    df = df[list(NORMALIZED_COLUMNS)]

    missing_days = find_missing_weekdays(df["observation_date"])
    pct_change = df["value"].pct_change().abs() * 100.0
    anomalous_dates = tuple(
        d.isoformat() for d in df.loc[pct_change > max_daily_jump_pct, "observation_date"]
    )

    quarantine_df = pd.DataFrame(quarantine_records)
    report = ValidationReport(
        series_id=series_id,
        total_input_rows=total_rows,
        valid_rows=len(df),
        quarantined_rows=len(quarantine_records),
        duplicate_dates_removed=duplicate_dates_removed,
        invalid_value_rows=invalid_value_rows,
        non_ok_status_rows=non_ok_status_rows,
        missing_weekdays_count=len(missing_days),
        missing_weekdays_sample=tuple(day.isoformat() for day in missing_days[-10:]),
        anomalous_jump_dates=anomalous_dates,
        min_date=df["observation_date"].iloc[0].isoformat(),
        max_date=df["observation_date"].iloc[-1].isoformat(),
        passed=len(df) > 0,
    )
    return df, quarantine_df, report
