"""Módulo de eventos institucionales, disponibilidad temporal y reacciones descriptivas."""

from radar_dolar.news.availability import (
    ResolvedAvailability,
    map_cutoff_date_to_obs_index,
    resolve_event_availability,
)
from radar_dolar.news.corpus import (
    CorpusMergeStats,
    events_to_dataframe,
    load_curated_events,
    merge_and_deduplicate_events,
)
from radar_dolar.news.event_study import (
    enrich_events_with_market_reactions,
    extract_event_zoom_window,
)
from radar_dolar.news.feeds import (
    DEFAULT_RAW_EVENTS_DIR,
    FeedFetchResult,
    fetch_feed_events,
    parse_rss_or_atom_xml,
    save_raw_feed_snapshot,
)
from radar_dolar.news.schema import (
    CATEGORY_LABELS,
    DEFAULT_EVENTS_CONFIG_PATH,
    PRECISION_LABELS,
    EventCategory,
    EventOrigin,
    EventRecord,
    EventsConfig,
    FeedSourceConfig,
    TimestampPrecision,
    build_event_id,
    canonicalize_url,
    load_events_config,
    normalize_title_key,
)

__all__ = [
    "CATEGORY_LABELS",
    "CorpusMergeStats",
    "DEFAULT_EVENTS_CONFIG_PATH",
    "DEFAULT_RAW_EVENTS_DIR",
    "EventCategory",
    "EventOrigin",
    "EventRecord",
    "EventsConfig",
    "FeedFetchResult",
    "FeedSourceConfig",
    "PRECISION_LABELS",
    "ResolvedAvailability",
    "TimestampPrecision",
    "build_event_id",
    "canonicalize_url",
    "enrich_events_with_market_reactions",
    "events_to_dataframe",
    "extract_event_zoom_window",
    "fetch_feed_events",
    "load_curated_events",
    "load_events_config",
    "map_cutoff_date_to_obs_index",
    "merge_and_deduplicate_events",
    "normalize_title_key",
    "parse_rss_or_atom_xml",
    "resolve_event_availability",
    "save_raw_feed_snapshot",
]
