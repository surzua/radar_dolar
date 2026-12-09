"""Análisis descriptivo de periodos, retornos y episodios destacados del USD/CLP.

Todas las métricas se calculan exclusivamente sobre observaciones válidas
disponibles e informan de manera explícita los días hábiles de calendario sin dato
(feriados bancarios o lagunas).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from radar_dolar.validation import find_missing_weekdays


@dataclass(frozen=True)
class HistorySummary:
    """Resumen descriptivo de una ventana histórica de USD/CLP."""

    start_date: date
    end_date: date
    n_observations: int
    first_date: date
    last_date: date
    first_value: float
    last_value: float
    abs_change_clp: float
    pct_change: float
    min_value: float
    min_date: date
    max_value: float
    max_date: date
    range_clp: float
    daily_volatility_pct: float | None
    missing_weekdays_count: int
    missing_weekdays: tuple[date, ...]
    window_df: pd.DataFrame
    top_episodes_df: pd.DataFrame


def get_period_bounds(
    preset: str,
    *,
    min_available: date,
    max_available: date,
) -> tuple[date, date]:
    """Traduce un selector rápido de ventana a fechas acotadas a la serie disponible."""
    presets_days = {
        "1M": 30,
        "3M": 90,
        "6M": 182,
        "1A": 365,
        "3A": 365 * 3,
        "5A": 365 * 5,
    }
    if preset == "YTD":
        candidate = date(max_available.year, 1, 1)
    elif preset == "Todo":
        candidate = min_available
    elif preset in presets_days:
        candidate = max_available - timedelta(days=presets_days[preset])
    else:
        msg = f"Preset de periodo no reconocido: {preset!r}"
        raise ValueError(msg)

    return max(min_available, candidate), max_available


def compute_history_metrics(
    df: pd.DataFrame,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    top_n_episodes: int = 10,
) -> HistorySummary:
    """Calcula métricas del periodo, cambios diarios y episodios de mayor movimiento."""
    if df.empty:
        msg = "La serie histórica está vacía."
        raise ValueError(msg)

    work = df.copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    work = work.sort_values("observation_date", ascending=True).reset_index(drop=True)

    # Retornos sobre la serie ordenada antes de recortar para preservar el cambio del primer día.
    work["prev_date"] = work["observation_date"].shift(1)
    work["prev_value"] = work["value"].shift(1)
    work["daily_diff_clp"] = work["value"] - work["prev_value"]
    work["daily_pct_change"] = (work["daily_diff_clp"] / work["prev_value"]) * 100.0
    work["log_return"] = work["value"].combine(
        work["prev_value"],
        lambda curr, prev: math.log(curr / prev) if pd.notna(prev) and prev > 0 else float("nan"),
    )

    effective_start = start_date or work["observation_date"].iloc[0]
    effective_end = end_date or work["observation_date"].iloc[-1]

    mask = (work["observation_date"] >= effective_start) & (
        work["observation_date"] <= effective_end
    )
    window = work.loc[mask].copy().reset_index(drop=True)
    if window.empty:
        msg = f"No hay observaciones disponibles entre {effective_start} y {effective_end}."
        raise ValueError(msg)

    first_row = window.iloc[0]
    last_row = window.iloc[-1]
    min_idx = window["value"].idxmin()
    max_idx = window["value"].idxmax()

    first_val = float(first_row["value"])
    last_val = float(last_row["value"])
    abs_change = last_val - first_val
    pct_change = (abs_change / first_val) * 100.0

    valid_daily = window["daily_pct_change"].dropna()
    daily_vol = float(valid_daily.std(ddof=1)) if len(valid_daily) >= 2 else None

    missing_days = find_missing_weekdays(
        window["observation_date"],
        start_date=effective_start,
        end_date=effective_end,
    )

    episodes = window.dropna(subset=["daily_pct_change"]).copy()
    if not episodes.empty:
        episodes["abs_daily_pct"] = episodes["daily_pct_change"].abs()
        episodes = (
            episodes.sort_values("abs_daily_pct", ascending=False)
            .head(max(1, top_n_episodes))
            .drop(columns=["abs_daily_pct"])
            .reset_index(drop=True)
        )

    return HistorySummary(
        start_date=effective_start,
        end_date=effective_end,
        n_observations=len(window),
        first_date=first_row["observation_date"],
        last_date=last_row["observation_date"],
        first_value=first_val,
        last_value=last_val,
        abs_change_clp=abs_change,
        pct_change=pct_change,
        min_value=float(window.loc[min_idx, "value"]),
        min_date=window.loc[min_idx, "observation_date"],
        max_value=float(window.loc[max_idx, "value"]),
        max_date=window.loc[max_idx, "observation_date"],
        range_clp=float(window.loc[max_idx, "value"] - window.loc[min_idx, "value"]),
        daily_volatility_pct=daily_vol,
        missing_weekdays_count=len(missing_days),
        missing_weekdays=tuple(missing_days),
        window_df=window,
        top_episodes_df=episodes,
    )


def prepare_export_csv(window_df: pd.DataFrame) -> bytes:
    """Prepara CSV UTF-8 con metadatos de serie y variación diaria para descarga."""
    export_cols = [
        col
        for col in (
            "series_id",
            "observation_date",
            "value",
            "unit",
            "daily_diff_clp",
            "daily_pct_change",
            "source",
            "available_at",
            "retrieved_at",
            "version",
        )
        if col in window_df.columns
    ]
    export_df = window_df[export_cols].copy()
    return export_df.to_csv(index=False).encode("utf-8")
