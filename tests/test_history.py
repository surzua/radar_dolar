"""Pruebas para métricas históricas, episodios y exportación CSV."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from radar_dolar.features import compute_history_metrics, get_period_bounds, prepare_export_csv


def _sample_series_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 1),
                "value": 980.0,
                "unit": "CLP/USD",
                "source": "BCCh",
                "available_at": "2026-12-01T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v1",
            },
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 2),
                "value": 990.0,
                "unit": "CLP/USD",
                "source": "BCCh",
                "available_at": "2026-12-02T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v1",
            },
            # 2026-12-03 falta (día hábil sin dato)
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 4),
                "value": 1030.0,
                "unit": "CLP/USD",
                "source": "BCCh",
                "available_at": "2026-12-04T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v1",
            },
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 7),
                "value": 1015.0,
                "unit": "CLP/USD",
                "source": "BCCh",
                "available_at": "2026-12-07T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v1",
            },
        ]
    )


def test_compute_history_metrics_returns_changes_gaps_and_top_episodes() -> None:
    summary = compute_history_metrics(_sample_series_df(), top_n_episodes=2)

    assert summary.n_observations == 4
    assert summary.first_date == date(2026, 12, 1)
    assert summary.last_date == date(2026, 12, 7)
    assert summary.abs_change_clp == pytest.approx(35.0)
    assert summary.pct_change == pytest.approx((35.0 / 980.0) * 100.0)
    assert summary.min_value == pytest.approx(980.0)
    assert summary.max_value == pytest.approx(1030.0)
    assert summary.missing_weekdays == (date(2026, 12, 3),)
    assert summary.missing_weekdays_count == 1
    assert summary.daily_volatility_pct is not None
    # Mayor movimiento absoluto fue el salto de 990 -> 1030 (+4.04%) el 2026-12-04.
    assert summary.top_episodes_df.iloc[0]["observation_date"] == date(2026, 12, 4)


def test_get_period_bounds_respects_available_range() -> None:
    start, end = get_period_bounds(
        "1A",
        min_available=date(2026, 6, 1),
        max_available=date(2026, 12, 7),
    )
    assert start == date(2026, 6, 1)
    assert end == date(2026, 12, 7)

    ytd_start, ytd_end = get_period_bounds(
        "YTD",
        min_available=date(2020, 1, 2),
        max_available=date(2026, 12, 7),
    )
    assert ytd_start == date(2026, 1, 1)
    assert ytd_end == date(2026, 12, 7)


def test_prepare_export_csv_includes_provenance_columns() -> None:
    summary = compute_history_metrics(_sample_series_df())
    csv_bytes = prepare_export_csv(summary.window_df)
    text = csv_bytes.decode("utf-8")

    assert "series_id,observation_date,value,unit" in text
    assert "F073.TCO.PRE.Z.D" in text
    assert "2026-12-07" in text
