"""Features textuales estrictamente causales derivadas de fichas estructuradas (Etapa 5).

Garantía anti-filtración:
Para cada observación hábil ``t`` de la serie BCCh (``observation_date[t]``), solo se
agregan fichas estructuradas cuya fecha de disponibilidad al corte ``18:00 America/Santiago``
cumpla ``available_cutoff_date <= observation_date[t]``. Ningún evento posterior al corte
altera las columnas textuales en ``t``.
"""

from __future__ import annotations

from datetime import date
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from radar_dolar.config import DEFAULT_TIMEZONE

TEXTUAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "evt_count_1d",
    "evt_count_5d",
    "evt_count_20d",
    "evt_dir_net_5d",
    "evt_dir_net_20d",
    "evt_ambiguous_5d",
    "evt_has_bcch_5d",
    "evt_has_fed_5d",
    "evt_has_cobre_5d",
    "evt_has_intervention_20d",
    "obs_since_last_event",
)

_DIRECTION_SIGN: dict[str, float] = {
    "upward_usd": 1.0,
    "downward_usd": -1.0,
    "ambiguous": 0.0,
}


def _resolve_available_cutoff_dates(
    extractions_df: pd.DataFrame,
    *,
    timezone: str = DEFAULT_TIMEZONE,
) -> pd.Series:
    if "available_cutoff_date" in extractions_df.columns:
        return pd.to_datetime(extractions_df["available_cutoff_date"]).dt.date
    tz = ZoneInfo(timezone)
    parsed = pd.to_datetime(extractions_df["available_at"], utc=True)
    return parsed.dt.tz_convert(tz).dt.date


def build_causal_textual_feature_matrix(
    series_df: pd.DataFrame,
    extractions_df: pd.DataFrame,
    *,
    timezone: str = DEFAULT_TIMEZONE,
    max_recency_obs: int = 60,
) -> pd.DataFrame:
    """Construye matriz causal de variables textuales alineada con ``series_df``."""
    if series_df.empty:
        msg = "series_df está vacío; no se pueden construir features textuales."
        raise ValueError(msg)

    work = series_df[["observation_date"]].copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    work = (
        work.drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )
    obs_dates: np.ndarray = work["observation_date"].to_numpy()
    n_obs = len(obs_dates)

    # Inicializar conteos diarios en índice de observación hábil BCCh
    daily_count = np.zeros(n_obs, dtype=float)
    daily_dir_net = np.zeros(n_obs, dtype=float)
    daily_ambiguous = np.zeros(n_obs, dtype=float)
    daily_bcch = np.zeros(n_obs, dtype=float)
    daily_fed = np.zeros(n_obs, dtype=float)
    daily_cobre = np.zeros(n_obs, dtype=float)
    daily_interv = np.zeros(n_obs, dtype=float)

    if not extractions_df.empty:
        ext = extractions_df.copy()
        avail_dates = _resolve_available_cutoff_dates(ext, timezone=timezone)
        ext["avail_date_resolved"] = avail_dates

        for row in ext.itertuples(index=False):
            avail_d: date = row.avail_date_resolved
            idx = int(np.searchsorted(obs_dates, avail_d, side="left"))
            if idx >= n_obs:
                continue
            daily_count[idx] += 1.0
            direction = str(row.direction_hypothesis)
            daily_dir_net[idx] += _DIRECTION_SIGN.get(direction, 0.0)
            if direction == "ambiguous":
                daily_ambiguous[idx] += 1.0

            topic = str(row.topic)
            if topic in {"politica_monetaria_bcch", "intervencion_cambiaria"}:
                daily_bcch[idx] += 1.0
            if topic == "intervencion_cambiaria":
                daily_interv[idx] += 1.0
            if topic == "politica_monetaria_fed":
                daily_fed[idx] += 1.0
            if topic == "cobre_commodities":
                daily_cobre[idx] += 1.0

    s_count = pd.Series(daily_count)
    s_dir = pd.Series(daily_dir_net)
    s_amb = pd.Series(daily_ambiguous)
    s_bcch = pd.Series(daily_bcch)
    s_fed = pd.Series(daily_fed)
    s_cobre = pd.Series(daily_cobre)
    s_interv = pd.Series(daily_interv)

    # Recencia causal: observaciones hábiles transcurridas desde el último evento disponible
    recency = np.full(n_obs, float(max_recency_obs), dtype=float)
    last_seen = -1
    for idx in range(n_obs):
        if daily_count[idx] > 0.0:
            last_seen = idx
        if last_seen >= 0:
            recency[idx] = float(min(idx - last_seen, max_recency_obs))

    out = pd.DataFrame({"observation_date": obs_dates})
    out["evt_count_1d"] = s_count.to_numpy(dtype=float)
    out["evt_count_5d"] = s_count.rolling(5, min_periods=1).sum().to_numpy(dtype=float)
    out["evt_count_20d"] = s_count.rolling(20, min_periods=1).sum().to_numpy(dtype=float)
    out["evt_dir_net_5d"] = s_dir.rolling(5, min_periods=1).sum().to_numpy(dtype=float)
    out["evt_dir_net_20d"] = s_dir.rolling(20, min_periods=1).sum().to_numpy(dtype=float)
    out["evt_ambiguous_5d"] = s_amb.rolling(5, min_periods=1).sum().to_numpy(dtype=float)
    out["evt_has_bcch_5d"] = (s_bcch.rolling(5, min_periods=1).sum() > 0.0).astype(float).to_numpy()
    out["evt_has_fed_5d"] = (s_fed.rolling(5, min_periods=1).sum() > 0.0).astype(float).to_numpy()
    out["evt_has_cobre_5d"] = (
        (s_cobre.rolling(5, min_periods=1).sum() > 0.0).astype(float).to_numpy()
    )
    out["evt_has_intervention_20d"] = (
        (s_interv.rolling(20, min_periods=1).sum() > 0.0).astype(float).to_numpy()
    )
    out["obs_since_last_event"] = recency
    return out
