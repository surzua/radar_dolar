"""Esquema Pydantic de extracción estructurada y registro de versiones (Etapa 5).

Implementa exactamente los campos exigidos en la sección 9 del roadmap:
``event_id``, ``source_url``, ``published_at``, ``available_at``, ``topic``,
``entities``, ``direction_hypothesis``, ``horizon``, ``evidence_span``,
``confidence``, ``model_version``, ``prompt_version`` y ``review_status``.

La dirección extraída (``direction_hypothesis``) es una **hipótesis ex ante del
extractor**, nunca una medición de efecto causal ni una señal de inversión.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

ExtractionTopic = Literal[
    "politica_monetaria_bcch",
    "intervencion_cambiaria",
    "politica_monetaria_fed",
    "hacienda_fisco",
    "cobre_commodities",
    "macro_chile",
    "otro",
]

DirectionHypothesis = Literal["upward_usd", "downward_usd", "ambiguous"]
ImpactHorizon = Literal["intraday_1d", "short_5d", "medium_20d", "unclear"]
ReviewStatus = Literal[
    "unreviewed",
    "human_verified",
    "human_corrected",
    "ambiguous_flagged",
]

TOPIC_LABELS: dict[str, str] = {
    "politica_monetaria_bcch": "Política monetaria BCCh (TPM / RPM)",
    "intervencion_cambiaria": "Intervención cambiaria / liquidez USD",
    "politica_monetaria_fed": "Política monetaria Fed (FOMC)",
    "hacienda_fisco": "Hacienda / operaciones fiscales USD",
    "cobre_commodities": "Cobre y commodities",
    "macro_chile": "Macroeconomía / coyuntura Chile",
    "otro": "Otro",
}

DIRECTION_LABELS: dict[str, str] = {
    "upward_usd": "Hipótesis presión al alza USD/CLP",
    "downward_usd": "Hipótesis presión a la baja USD/CLP",
    "ambiguous": "Ambigua / neutra",
}

HORIZON_LABELS: dict[str, str] = {
    "intraday_1d": "Corto inmediato (1 obs.)",
    "short_5d": "Semanal (5 obs.)",
    "medium_20d": "Mensual (20 obs.)",
    "unclear": "No claro",
}

REVIEW_STATUS_LABELS: dict[str, str] = {
    "unreviewed": "Sin revisión humana",
    "human_verified": "Verificada por humano",
    "human_corrected": "Corregida por humano",
    "ambiguous_flagged": "Marcada como ambigua",
}


class RawLLMExtractionPayload(BaseModel):
    """Subconjunto JSON que debe devolver cualquier extractor LLM (o manual)."""

    model_config = ConfigDict(extra="ignore")

    topic: ExtractionTopic
    entities: list[str] = Field(default_factory=list, max_length=10)
    direction_hypothesis: DirectionHypothesis
    horizon: ImpactHorizon
    evidence_span: str = Field(default="", max_length=240)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("entities")
    @classmethod
    def _clean_entities(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in values:
            txt = re.sub(r"\s+", " ", str(item)).strip()
            if txt and txt.lower() not in seen:
                seen.add(txt.lower())
                cleaned.append(txt[:60])
        return cleaned[:10]

    @field_validator("evidence_span")
    @classmethod
    def _clean_span(cls, value: str) -> str:
        return re.sub(r"\s+", " ", value).strip()[:240]


class EventExtractionRecord(BaseModel):
    """Ficha estructurada completa de un evento con trazabilidad y versión de prompt/modelo."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(min_length=4)
    source_url: str = Field(min_length=8)
    published_at: str = Field(min_length=8)
    available_at: datetime
    topic: ExtractionTopic
    entities: tuple[str, ...] = ()
    direction_hypothesis: DirectionHypothesis
    horizon: ImpactHorizon
    evidence_span: str = Field(default="", max_length=240)
    confidence: float = Field(ge=0.0, le=1.0)
    model_version: str = Field(min_length=2, max_length=120)
    prompt_version: str = Field(min_length=2, max_length=80)
    review_status: ReviewStatus = "unreviewed"

    # Metadatos operativos (coste, reproducibilidad, origen)
    extractor_backend: str = Field(default="local_rule_baseline", max_length=60)
    prompt_sha256: str = Field(default="", max_length=64)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)

    @field_validator("source_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            msg = f"source_url inválida: {value!r}"
            raise ValueError(msg)
        return value.strip()

    @field_validator("available_at")
    @classmethod
    def _require_tz(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            msg = "available_at debe incluir zona horaria explícita."
            raise ValueError(msg)
        return value.astimezone(UTC)

    @field_validator("evidence_span")
    @classmethod
    def _clean_evidence(cls, value: str) -> str:
        return re.sub(r"\s+", " ", value).strip()[:240]


class ExtractionErrorRecord(BaseModel):
    """Registro auditable de fallos de extracción, licencia o validación JSON."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    backend: str
    model_version: str
    prompt_version: str
    error_type: Literal[
        "license_blocked", "api_error", "json_parse_error", "validation_error", "budget_exceeded"
    ]
    error_message: str
    logged_at_utc: datetime


def load_prompt_template(path: Path) -> tuple[str, str]:
    """Lee el prompt congelado y retorna ``(contenido, sha256_hex)``."""
    text = path.read_text(encoding="utf-8").strip()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, digest
