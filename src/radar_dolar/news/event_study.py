"""Cálculo descriptivo de ventanas de reacción USD/CLP alrededor de eventos (Etapa 4).

Principios metodológicos:
- Ventanas definidas ex ante en observaciones hábiles de ``F073.TCO.PRE.Z.D`` (no días calendario).
- Distinción explícita entre fecha de publicación original y corte efectivo de disponibilidad.
- Detección automática de eventos concurrentes en ``[t0 - k, t0 + k]`` para recordar que las
  reacciones mostradas son estrictamente **descriptivas** y no demuestran causalidad.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from radar_dolar.news.availability import map_cutoff_date_to_obs_index


def _prepare_sorted_series(series_df: pd.DataFrame) -> pd.DataFrame:
    work = series_df[["observation_date", "value"]].copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = (
        work.dropna(subset=["observation_date", "value"])
        .drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )
    return work


def enrich_events_with_market_reactions(
    events_df: pd.DataFrame,
    series_df: pd.DataFrame,
    *,
    pre_windows_obs: Sequence[int] = (5, 1),
    post_windows_obs: Sequence[int] = (1, 5, 20),
    concurrent_window_obs: int = 2,
) -> pd.DataFrame:
    """Cruza cada evento con la serie BCCh y calcula movimientos antes/después."""
    if events_df.empty:
        return events_df.copy()

    work_events = events_df.copy()
    work_events["available_cutoff_date"] = pd.to_datetime(
        work_events["available_cutoff_date"]
    ).dt.date
    work_events["published_date"] = pd.to_datetime(work_events["published_date"]).dt.date

    if series_df.empty:
        work_events["market_obs_index"] = pd.NA
        work_events["market_obs_date"] = None
        work_events["anchor_price_clp"] = float("nan")
        work_events["concurrent_events_count"] = 0
        return work_events

    series = _prepare_sorted_series(series_df)
    obs_dates = series["observation_date"].to_numpy()
    prices = series["value"].to_numpy(dtype=float)
    log_returns_1d = np.concatenate([[np.nan], np.diff(np.log(prices))])
    n_obs = len(prices)

    mapped_indices: list[int | None] = [
        map_cutoff_date_to_obs_index(cutoff_date, obs_dates)
        for cutoff_date in work_events["available_cutoff_date"].tolist()
    ]

    # Contar eventos concurrentes dentro de +/- concurrent_window_obs observaciones hábiles
    valid_mapped = [idx for idx in mapped_indices if idx is not None]
    concurrent_counts: list[int] = []
    for idx in mapped_indices:
        if idx is None:
            concurrent_counts.append(0)
        else:
            nearby = sum(1 for other in valid_mapped if abs(other - idx) <= concurrent_window_obs)
            concurrent_counts.append(max(0, nearby - 1))

    extra_rows: list[dict[str, Any]] = []
    for idx, conc in zip(mapped_indices, concurrent_counts, strict=True):
        row_data: dict[str, Any] = {
            "market_obs_index": idx if idx is not None else -1,
            "market_obs_date": obs_dates[idx] if idx is not None else None,
            "anchor_price_clp": float(prices[idx]) if idx is not None else float("nan"),
            "concurrent_events_count": int(conc),
        }

        # Volatilidad realizada trailing (20 obs.) para contextualizar magnitud
        vol_20 = float("nan")
        if idx is not None and idx >= 20:
            trail = log_returns_1d[idx - 19 : idx + 1]
            valid_trail = trail[np.isfinite(trail)]
            if valid_trail.size >= 5:
                vol_20 = float(np.std(valid_trail, ddof=1))
        row_data["trailing_vol_20d_pct"] = vol_20 * 100.0 if math.isfinite(vol_20) else float("nan")

        for w in pre_windows_obs:
            ret_pct = float("nan")
            diff_clp = float("nan")
            if idx is not None and idx - w >= 0:
                p_prev = float(prices[idx - w])
                p_now = float(prices[idx])
                ret_pct = ((p_now / p_prev) - 1.0) * 100.0
                diff_clp = p_now - p_prev
            row_data[f"pre_{w}d_return_pct"] = ret_pct
            row_data[f"pre_{w}d_diff_clp"] = diff_clp

        for w in post_windows_obs:
            ret_pct = float("nan")
            diff_clp = float("nan")
            z_score = float("nan")
            if idx is not None and idx + w < n_obs:
                p_now = float(prices[idx])
                p_fut = float(prices[idx + w])
                ret_pct = ((p_fut / p_now) - 1.0) * 100.0
                diff_clp = p_fut - p_now
                if math.isfinite(vol_20) and vol_20 > 1e-8:
                    z_score = math.log(p_fut / p_now) / (vol_20 * math.sqrt(float(w)))
            row_data[f"post_{w}d_return_pct"] = ret_pct
            row_data[f"post_{w}d_diff_clp"] = diff_clp
            row_data[f"post_{w}d_zscore"] = z_score

        extra_rows.append(row_data)

    extra_df = pd.DataFrame(extra_rows, index=work_events.index)
    return pd.concat([work_events, extra_df], axis=1)


def extract_event_zoom_window(
    series_df: pd.DataFrame,
    *,
    market_obs_index: int,
    pre_obs: int = 10,
    post_obs: int = 20,
) -> pd.DataFrame:
    """Extrae la ventana local ``[-pre_obs, +post_obs]`` alrededor de ``market_obs_index``."""
    if series_df.empty or market_obs_index < 0:
        return pd.DataFrame(
            columns=[
                "rel_obs",
                "observation_date",
                "value",
                "diff_from_anchor_clp",
                "cum_return_pct",
            ]
        )

    series = _prepare_sorted_series(series_df)
    n_obs = len(series)
    if market_obs_index >= n_obs:
        return pd.DataFrame(
            columns=[
                "rel_obs",
                "observation_date",
                "value",
                "diff_from_anchor_clp",
                "cum_return_pct",
            ]
        )

    start_idx = max(0, market_obs_index - max(1, pre_obs))
    end_idx = min(n_obs - 1, market_obs_index + max(1, post_obs))
    anchor_price = float(series["value"].iloc[market_obs_index])

    window = series.iloc[start_idx : end_idx + 1].copy()
    window["rel_obs"] = np.arange(start_idx - market_obs_index, end_idx - market_obs_index + 1)
    window["diff_from_anchor_clp"] = window["value"] - anchor_price
    window["cum_return_pct"] = ((window["value"] / anchor_price) - 1.0) * 100.0
    return window.reset_index(drop=True)
