"""Pruebas del estudio descriptivo de ventanas y eventos concurrentes (Etapa 4)."""

from __future__ import annotations

import math
from datetime import date

import pandas as pd

from radar_dolar.news import (
    enrich_events_with_market_reactions,
    extract_event_zoom_window,
)


def _sample_bcch_series(n: int = 60) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n).date
    # Serie determinista con salto conocido en índice 30 -> 31 (+5%)
    prices = [900.0 + idx * 1.0 for idx in range(n)]
    for idx in range(31, n):
        prices[idx] = prices[30] * 1.05 + (idx - 31) * 0.5
    return pd.DataFrame(
        {
            "observation_date": dates,
            "value": prices,
        }
    )


def test_event_study_computes_exact_windows_and_concurrent_counts() -> None:
    series_df = _sample_bcch_series(60)
    d30 = series_df["observation_date"].iloc[30]
    d31 = series_df["observation_date"].iloc[31]

    events_df = pd.DataFrame(
        [
            {
                "event_id": "evt_1",
                "title": "Evento principal",
                "published_date": d30,
                "available_cutoff_date": d30,
                "category": "bcch",
                "timestamp_precision": "exact",
            },
            {
                "event_id": "evt_2",
                "title": "Evento simultáneo +1 obs.",
                "published_date": d31,
                "available_cutoff_date": d31,
                "category": "fed",
                "timestamp_precision": "exact",
            },
        ]
    )

    enriched = enrich_events_with_market_reactions(
        events_df,
        series_df,
        pre_windows_obs=(5, 1),
        post_windows_obs=(1, 5, 20),
        concurrent_window_obs=2,
    )
    row0 = enriched.iloc[0]
    assert int(row0["market_obs_index"]) == 30
    assert row0["market_obs_date"] == d30
    # Salto exacto +5,0% entre t30 y t31
    assert math.isclose(float(row0["post_1d_return_pct"]), 5.0, abs_tol=1e-6)
    assert math.isfinite(float(row0["pre_5d_return_pct"]))
    assert math.isfinite(float(row0["post_20d_return_pct"]))
    assert int(row0["concurrent_events_count"]) == 1

    zoom = extract_event_zoom_window(series_df, market_obs_index=30, pre_obs=10, post_obs=20)
    assert len(zoom) == 31
    assert int(zoom["rel_obs"].min()) == -10
    assert int(zoom["rel_obs"].max()) == 20
    t0_row = zoom.loc[zoom["rel_obs"] == 0].iloc[0]
    assert math.isclose(float(t0_row["cum_return_pct"]), 0.0, abs_tol=1e-12)


def test_event_study_handles_edge_dates_and_empty_series() -> None:
    series_df = _sample_bcch_series(10)
    events_df = pd.DataFrame(
        [
            {
                "event_id": "evt_future",
                "title": "Evento posterior al último dato",
                "published_date": date(2030, 1, 1),
                "available_cutoff_date": date(2030, 1, 2),
                "category": "fed",
                "timestamp_precision": "date_only_conservative",
            }
        ]
    )
    enriched = enrich_events_with_market_reactions(events_df, series_df)
    assert int(enriched.iloc[0]["market_obs_index"]) == -1
    assert pd.isna(enriched.iloc[0]["post_1d_return_pct"])

    empty_zoom = extract_event_zoom_window(series_df, market_obs_index=-1)
    assert empty_zoom.empty
