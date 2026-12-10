"""Esquemas Pydantic y configuración congelada para la Cronología de eventos (Etapa 4).

Contrato diseñado para:
- Auditar procedencia, enlace oficial, zona horaria, fecha de captura y licencia.
- Distinguir explícitamente eventos con hora exacta vs. fecha sin hora (corte conservador).
- Servir como entrada limpia y sin filtración temporal para la Etapa 5 (LLM).
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from datetime import date, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse, urlunparse
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator

from radar_dolar.config import DEFAULT_CUTOFF_HOUR, DEFAULT_TIMEZONE

DEFAULT_EVENTS_CONFIG_PATH = Path("configs/events_sources.toml")

EventCategory = Literal["bcch", "fed", "hacienda", "cobre", "economia_chile"]
TimestampPrecision = Literal["exact", "date_only_conservative"]
EventOrigin = Literal["curated", "rss_feed"]

CATEGORY_LABELS: dict[str, str] = {
    "bcch": "BCCh (política monetaria / cambiaria)",
    "fed": "Reserva Federal (Fed / FOMC)",
    "hacienda": "Ministerio de Hacienda / Fisco",
    "cobre": "Cobre y commodities",
    "economia_chile": "Economía chilena / coyuntura",
}

PRECISION_LABELS: dict[str, str] = {
    "exact": "Hora exacta verificada",
    "date_only_conservative": "Solo fecha (corte conservador)",
}


def canonicalize_url(raw_url: str) -> str:
    """Normaliza una URL HTTP(S) para deduplicación determinista."""
    cleaned = raw_url.strip()
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def normalize_title_key(title: str) -> str:
    """Normaliza un título para detectar duplicados entre fuentes."""
    lowered = title.strip().lower()
    return re.sub(r"[^a-z0-9áéíóúñ]+", " ", lowered).strip()


def build_event_id(url: str, source: str, published_date: date, title: str) -> str:
    """Genera un identificador determinista corto a partir de URL canónica o clave de metadatos."""
    canon = canonicalize_url(url)
    # Incluir fecha y título normalizado cuando varios hitos comparten una página índice oficial
    raw_key = (
        f"{canon}|{source.strip().lower()}|"
        f"{published_date.isoformat()}|{normalize_title_key(title)}"
    )
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    return f"evt_{digest}"


class FeedSourceConfig(BaseModel):
    """Configuración auditable de un feed institucional permitido (RSS/Atom)."""

    model_config = ConfigDict(frozen=True)

    source_id: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    category: EventCategory
    url: str = Field(min_length=8)
    original_timezone: str = "UTC"
    enabled: bool = True
    max_items: int = Field(default=25, ge=1, le=200)
    timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    license_note: str = Field(min_length=5)
    allow_excerpt: bool = False
    allow_third_party_llm: bool = False

    @field_validator("url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            msg = f"URL de feed inválida: {value!r}"
            raise ValueError(msg)
        return value.strip()

    @field_validator("original_timezone")
    @classmethod
    def _validate_tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value


class EventsConfig(BaseModel):
    """Configuración global congelada del corpus de eventos y ventanas descriptivas."""

    model_config = ConfigDict(frozen=True)

    corpus_id: str = "events_v1"
    timezone: str = DEFAULT_TIMEZONE
    cutoff_hour: int = Field(default=DEFAULT_CUTOFF_HOUR, ge=0, le=23)
    curated_events_path: Path = Path("data/events/curated_events.jsonl")
    pre_windows_obs: tuple[int, ...] = (5, 1)
    post_windows_obs: tuple[int, ...] = (1, 5, 20)
    zoom_pre_obs: int = Field(default=10, ge=1, le=60)
    zoom_post_obs: int = Field(default=20, ge=1, le=120)
    concurrent_window_obs: int = Field(default=2, ge=0, le=10)
    feeds: tuple[FeedSourceConfig, ...] = ()

    @field_validator("timezone")
    @classmethod
    def _validate_tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value


def load_events_config(path: Path = DEFAULT_EVENTS_CONFIG_PATH) -> EventsConfig:
    """Carga la configuración congelada de fuentes y ventanas desde TOML."""
    if not path.exists():
        return EventsConfig()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    feeds = tuple(FeedSourceConfig(**item) for item in data.get("feeds", []))
    return EventsConfig(
        corpus_id=str(data.get("corpus_id", "events_v1")),
        timezone=str(data.get("timezone", DEFAULT_TIMEZONE)),
        cutoff_hour=int(data.get("cutoff_hour", DEFAULT_CUTOFF_HOUR)),
        curated_events_path=Path(
            str(data.get("curated_events_path", "data/events/curated_events.jsonl"))
        ),
        pre_windows_obs=tuple(int(w) for w in data.get("pre_windows_obs", (5, 1))),
        post_windows_obs=tuple(int(w) for w in data.get("post_windows_obs", (1, 5, 20))),
        zoom_pre_obs=int(data.get("zoom_pre_obs", 10)),
        zoom_post_obs=int(data.get("zoom_post_obs", 20)),
        concurrent_window_obs=int(data.get("concurrent_window_obs", 2)),
        feeds=feeds,
    )


class EventRecord(BaseModel):
    """Registro validado de evento institucional/económico sin texto protegido."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(min_length=4)
    title: str = Field(min_length=4, max_length=280)
    url: str = Field(min_length=8)
    canonical_url: str = Field(min_length=8)
    source: str = Field(min_length=2, max_length=160)
    source_id: str = Field(min_length=2, max_length=80)
    category: EventCategory
    origin: EventOrigin
    published_at_raw: str = Field(min_length=8)
    original_timezone: str
    published_date: date
    published_at_utc: datetime | None = None
    published_at_santiago: datetime | None = None
    timestamp_precision: TimestampPrecision
    available_cutoff_date: date
    available_at_utc: datetime
    captured_at_utc: datetime
    license_note: str = Field(min_length=5, max_length=320)
    excerpt: str = Field(default="", max_length=320)

    @field_validator("url", "canonical_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            msg = f"URL inválida en EventRecord: {value!r}"
            raise ValueError(msg)
        return value.strip()

    @field_validator("original_timezone")
    @classmethod
    def _validate_tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value

    @field_validator("available_at_utc", "captured_at_utc")
    @classmethod
    def _require_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            msg = "Los timestamps UTC deben incluir zona horaria explícita."
            raise ValueError(msg)
        return value

    @field_validator("title", "source", "license_note", "excerpt")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return re.sub(r"\s+", " ", value).strip()
