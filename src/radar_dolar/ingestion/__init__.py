"""Módulo de ingestión de series oficiales (BCCh) y respaldo por snapshots."""

from radar_dolar.ingestion.bcch import (
    BCCH_ENDPOINT,
    BCCH_SOURCE_NAME,
    BCChAPIError,
    BCChClient,
    BCChCredentials,
    FetchOutcome,
    RateObservation,
    get_latest_usd_clp_with_fallback,
    load_latest_snapshot,
    parse_bcch_series_history,
    save_snapshot,
)

__all__ = [
    "BCCH_ENDPOINT",
    "BCCH_SOURCE_NAME",
    "BCChAPIError",
    "BCChClient",
    "BCChCredentials",
    "FetchOutcome",
    "RateObservation",
    "get_latest_usd_clp_with_fallback",
    "load_latest_snapshot",
    "parse_bcch_series_history",
    "save_snapshot",
]
