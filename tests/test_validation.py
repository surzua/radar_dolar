"""Pruebas de contratos y validación de calidad de datos."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

from radar_dolar.config import BCCH_USD_OBSERVADO_SERIES_ID
from radar_dolar.validation import (
    NORMALIZED_COLUMNS,
    find_missing_weekdays,
    validate_and_normalize_series,
)


def test_validate_and_normalize_enforces_schema_uniqueness_and_quarantine() -> None:
    raw = pd.DataFrame(
        [
            {"indexDateString": "02-12-2026", "value": "980.50", "status_code": "OK"},
            {"indexDateString": "02-12-2026", "value": "981.00", "status_code": "OK"},  # duplicado
            {"indexDateString": "03-12-2026", "value": "-10.0", "status_code": "OK"},  # negativo
            {"indexDateString": "04-12-2026", "value": "NaN", "status_code": "ND"},  # feriado/ND
            {"indexDateString": "fecha-mala", "value": "990.0", "status_code": "OK"},  # inválida
            {"indexDateString": "07-12-2026", "value": "1035.90", "status_code": "OK"},
        ]
    )

    valid_df, quarantine_df, report = validate_and_normalize_series(
        raw,
        series_id=BCCH_USD_OBSERVADO_SERIES_ID,
        source="BCCh",
        retrieved_at_utc=datetime(2026, 12, 8, 21, 0, tzinfo=UTC),
        version="v20261208T210000Z",
    )

    assert report.passed is True
    assert list(valid_df.columns) == list(NORMALIZED_COLUMNS)
    assert len(valid_df) == 2
    assert valid_df["observation_date"].tolist() == [date(2026, 12, 2), date(2026, 12, 7)]
    assert valid_df["value"].tolist() == [981.0, 1035.9]
    assert report.duplicate_dates_removed == 1
    assert report.invalid_value_rows == 1
    assert report.non_ok_status_rows == 1
    assert len(quarantine_df) == 3  # negativo + fecha mala + duplicado
    assert report.missing_weekdays_count == 2  # 03-12 y 04-12 (jueves y viernes)


def test_validate_flags_anomalous_daily_jump() -> None:
    raw = pd.DataFrame(
        [
            {"indexDateString": "01-12-2026", "value": "900.0", "status_code": "OK"},
            {"indexDateString": "02-12-2026", "value": "1050.0", "status_code": "OK"},  # +16.7%
        ]
    )

    _, _, report = validate_and_normalize_series(
        raw,
        series_id=BCCH_USD_OBSERVADO_SERIES_ID,
        source="BCCh",
        retrieved_at_utc=datetime(2026, 12, 8, 21, 0, tzinfo=UTC),
        version="v1",
        max_daily_jump_pct=10.0,
    )

    assert report.anomalous_jump_dates == ("2026-12-02",)


def test_find_missing_weekdays_skips_weekends() -> None:
    # 2026-12-04 es viernes; 2026-12-07 es lunes -> 0 días hábiles faltantes.
    missing = find_missing_weekdays([date(2026, 12, 4), date(2026, 12, 7)])
    assert missing == []
