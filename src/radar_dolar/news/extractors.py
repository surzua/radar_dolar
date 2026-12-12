"""Extractores intercambiables (manual, baseline local, OpenAI-compatible/Ollama y Gemini).

Principios de seguridad, licencia y honestidad:
- Nunca enviar contenido a terceros si ``source_id`` no está autorizado en
  ``allowed_third_party_sources``.
- Alternativa manual y baseline local determinista siempre operativas sin presupuesto.
- Presupuesto máximo (``max_cost_usd``) y límite de lote (``max_batch_size``) estrictos.
- Todo error de JSON, esquema o red queda registrado explícitamente para medir tasa de extracción.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

import pandas as pd
import requests
from pydantic import ValidationError

from radar_dolar.news.extraction import (
    DirectionHypothesis,
    EventExtractionRecord,
    ExtractionErrorRecord,
    ExtractionTopic,
    ImpactHorizon,
    RawLLMExtractionPayload,
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.S)


@dataclass(frozen=True)
class ExtractionBatchResult:
    """Resultado consolidado y telemetría de un lote de extracción."""

    records: tuple[EventExtractionRecord, ...]
    errors: tuple[ExtractionErrorRecord, ...]
    backend_name: str
    model_version: str
    prompt_version: str
    prompt_sha256: str
    total_attempted: int
    succeeded: int
    failed: int
    skipped_license: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    avg_latency_ms: float
    reused_cached: int = 0

    @property
    def extraction_rate_pct(self) -> float:
        if self.total_attempted == 0:
            return 0.0
        return (self.succeeded / self.total_attempted) * 100.0


class BaseEventExtractor(Protocol):
    """Interfaz común de extractores estructurados de Etapa 5."""

    backend_name: str
    model_version: str
    sends_to_third_party: bool

    def extract_single(
        self,
        event_row: dict[str, Any],
        *,
        prompt_text: str,
        prompt_version: str,
        prompt_sha256: str,
    ) -> EventExtractionRecord:
        """Extrae una ficha validada para un evento individual."""
        ...


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    msg = "La respuesta del modelo no contiene un objeto JSON válido."
    raise ValueError(msg)


def _clean_opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


@dataclass(frozen=True)
class LLMSettings:
    """Configuración segura de backend LLM sin exponer claves en repr."""

    backend: Literal["local_rule", "gemini", "openai_compatible"] = "local_rule"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_request_delay_seconds: float = 0.35
    llm_api_key: str | None = None
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:7b"

    def __repr__(self) -> str:
        return (
            f"LLMSettings(backend={self.backend!r}, "
            f"active_model={self.active_model_label!r}, "
            f"uses_third_party={self.uses_third_party!r})"
        )

    @property
    def active_model_label(self) -> str:
        if self.backend == "gemini":
            return self.gemini_model
        if self.backend == "openai_compatible":
            return self.llm_model
        return "local_rule_baseline_v1"

    @property
    def uses_third_party(self) -> bool:
        if self.backend == "gemini":
            return True
        if self.backend == "openai_compatible":
            return not _is_localhost_url(self.llm_base_url)
        return False

    @classmethod
    def from_mapping(cls, source: Mapping[str, Any] | None = None) -> LLMSettings:
        """Resuelve configuración LLM desde entorno o ``st.secrets`` con prioridad explícita.

        Orden de resolución cuando ``LLM_BACKEND`` no se fija manualmente (o es ``auto``):
        1. ``gemini`` si existe ``GEMINI_API_KEY`` o ``GOOGLE_API_KEY``.
        2. ``openai_compatible`` si existe ``LLM_API_KEY``, ``OPENAI_API_KEY`` o ``LLM_BASE_URL``.
        3. ``local_rule`` (costo $0, determinista, sin envío a terceros).
        """
        data = os.environ if source is None else source
        explicit = (_clean_opt_str(data.get("LLM_BACKEND")) or "auto").lower()
        gemini_key = _clean_opt_str(data.get("GEMINI_API_KEY")) or _clean_opt_str(
            data.get("GOOGLE_API_KEY")
        )
        gemini_model = _clean_opt_str(data.get("GEMINI_MODEL")) or "gemini-3.5-flash-lite"
        raw_delay = _clean_opt_str(data.get("GEMINI_REQUEST_DELAY_SECONDS"))
        gemini_delay = 0.35
        if raw_delay is not None:
            try:
                gemini_delay = max(0.0, float(raw_delay))
            except ValueError:
                gemini_delay = 0.35
        llm_key = _clean_opt_str(data.get("LLM_API_KEY")) or _clean_opt_str(
            data.get("OPENAI_API_KEY")
        )
        raw_base_url = _clean_opt_str(data.get("LLM_BASE_URL"))
        llm_base_url = raw_base_url or "http://localhost:11434/v1"
        llm_model = _clean_opt_str(data.get("LLM_MODEL")) or "qwen2.5:7b"

        resolved_backend: Literal["local_rule", "gemini", "openai_compatible"]
        if explicit in {"gemini", "gemini_api"} and gemini_key:
            resolved_backend = "gemini"
        elif explicit in {"openai_compatible", "ollama", "local_llm", "openai"}:
            resolved_backend = "openai_compatible"
        elif explicit in {"local_rule", "baseline", "rule"}:
            resolved_backend = "local_rule"
        elif gemini_key:
            resolved_backend = "gemini"
        elif llm_key or raw_base_url:
            resolved_backend = "openai_compatible"
        else:
            resolved_backend = "local_rule"

        return cls(
            backend=resolved_backend,
            gemini_api_key=gemini_key,
            gemini_model=gemini_model,
            gemini_request_delay_seconds=gemini_delay,
            llm_api_key=llm_key,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
        )

    def build_extractor(
        self,
        *,
        request_delay_seconds: float | None = None,
    ) -> BaseEventExtractor:
        """Instancia el extractor correspondiente a esta configuración."""
        if self.backend == "gemini":
            if not self.gemini_api_key:
                msg = "LLM_BACKEND='gemini' requiere GEMINI_API_KEY."
                raise ValueError(msg)
            delay = (
                self.gemini_request_delay_seconds
                if request_delay_seconds is None
                else max(0.0, float(request_delay_seconds))
            )
            return GeminiAPIExtractor(
                api_key=self.gemini_api_key,
                model_version=self.gemini_model,
                request_delay_seconds=delay,
            )
        if self.backend == "openai_compatible":
            return OpenAICompatibleLLMExtractor(
                base_url=self.llm_base_url,
                model_version=self.llm_model,
                api_key=self.llm_api_key,
            )
        return LocalRuleBaselineExtractor()


def _is_localhost_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _build_user_message(event_row: dict[str, Any]) -> str:
    return (
        f"Fuente: {event_row.get('source', '')}\n"
        f"Categoría base: {event_row.get('category', '')}\n"
        f"Fecha de publicación: {event_row.get('published_at_raw', '')}\n"
        f"Título: {event_row.get('title', '')}\n"
        f"Extracto permitido: {event_row.get('excerpt', '')}\n"
    )


def _assemble_record(
    event_row: dict[str, Any],
    payload: RawLLMExtractionPayload,
    *,
    backend_name: str,
    model_version: str,
    prompt_version: str,
    prompt_sha256: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
    latency_ms: float = 0.0,
    review_status: str = "unreviewed",
) -> EventExtractionRecord:
    avail_raw = event_row["available_at_utc"]
    avail_dt = (
        avail_raw
        if isinstance(avail_raw, datetime)
        else datetime.fromisoformat(str(avail_raw).replace("Z", "+00:00"))
    )
    return EventExtractionRecord(
        event_id=str(event_row["event_id"]),
        source_url=str(event_row["url"]),
        published_at=str(event_row["published_at_raw"]),
        available_at=avail_dt,
        topic=payload.topic,
        entities=tuple(payload.entities),
        direction_hypothesis=payload.direction_hypothesis,
        horizon=payload.horizon,
        evidence_span=payload.evidence_span or str(event_row.get("title", ""))[:200],
        confidence=payload.confidence,
        model_version=model_version,
        prompt_version=prompt_version,
        review_status=review_status,  # type: ignore[arg-type]
        extractor_backend=backend_name,
        prompt_sha256=prompt_sha256,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=estimated_cost_usd,
        latency_ms=latency_ms,
    )


class LocalRuleBaselineExtractor:
    """Extractor local determinista (costo $0, sin terceros) como línea base auditable.

    No simula un LLM: se identifica explícitamente como ``local_rule_baseline_v1`` para
    contrastar contra modelos LLM reales y mantener operativa la etapa sin API externa.
    """

    backend_name: str = "local_rule_baseline"
    model_version: str = "local_rule_baseline_v1"
    sends_to_third_party: bool = False

    def extract_single(
        self,
        event_row: dict[str, Any],
        *,
        prompt_text: str,
        prompt_version: str,
        prompt_sha256: str,
    ) -> EventExtractionRecord:
        del prompt_text
        t0 = time.perf_counter()
        title = str(event_row.get("title", ""))
        excerpt = str(event_row.get("excerpt", ""))
        cat = str(event_row.get("category", "otro"))
        combined = f"{title} {excerpt}".lower()

        topic = self._infer_topic(cat, combined)
        entities = self._infer_entities(cat, combined)
        direction, confidence = self._infer_direction_and_confidence(topic, combined)
        horizon = self._infer_horizon(topic, combined)
        span = (excerpt if excerpt else title).strip()[:220]

        payload = RawLLMExtractionPayload(
            topic=topic,
            entities=entities,
            direction_hypothesis=direction,
            horizon=horizon,
            evidence_span=span,
            confidence=confidence,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _assemble_record(
            event_row,
            payload,
            backend_name=self.backend_name,
            model_version=self.model_version,
            prompt_version=prompt_version,
            prompt_sha256=prompt_sha256,
            latency_ms=round(elapsed_ms, 3),
        )

    @staticmethod
    def _infer_topic(category: str, text: str) -> ExtractionTopic:
        if "intervenci" in text and ("cambiaria" in text or "dólar" in text or "dolar" in text):
            return "intervencion_cambiaria"
        if category == "bcch":
            return "politica_monetaria_bcch"
        if category == "fed":
            return "politica_monetaria_fed"
        if category == "hacienda":
            return "hacienda_fisco"
        if category == "cobre":
            return "cobre_commodities"
        if category == "economia_chile":
            return "macro_chile"
        return "otro"

    @staticmethod
    def _infer_entities(category: str, text: str) -> list[str]:
        candidates = [
            ("BCCh", ("bcch", "banco central de chile", "tpm", "rpm")),
            ("FOMC", ("fomc", "federal open market committee")),
            ("Federal Reserve", ("federal reserve", "fed ", "federal funds")),
            ("Ministerio de Hacienda", ("hacienda", "fisco", "fiscal")),
            ("Cobre", ("cobre", "cochilco", "copper")),
            ("USD/CLP", ("dólar", "dolar", "usd/clp", "cambiaria", "peso chileno")),
        ]
        found = [label for label, kws in candidates if any(kw in text for kw in kws)]
        if not found:
            fallback = {
                "bcch": "BCCh",
                "fed": "Federal Reserve",
                "hacienda": "Ministerio de Hacienda",
                "cobre": "Cobre",
                "economia_chile": "Economía Chile",
            }
            found = [fallback.get(category, "Mercado FX")]
        return found[:6]

    @staticmethod
    def _infer_direction_and_confidence(
        topic: ExtractionTopic,
        text: str,
    ) -> tuple[DirectionHypothesis, float]:
        # Intervención cambiaria vendedora o liquidaciones fiscales -> presión a la baja USD/CLP
        if topic == "intervencion_cambiaria":
            if "cierra programa" in text or "finalización" in text or "término" in text:
                return "ambiguous", 0.50
            return "downward_usd", 0.80

        if topic == "politica_monetaria_fed":
            if any(
                k in text for k in ("minutes of", "schedule", "speech", "testimony", "projections")
            ):
                return "ambiguous", 0.45
            if any(k in text for k in ("raise the target range", "sube tasa", "alza", "alzas")):
                return "upward_usd", 0.72
            if any(
                k in text
                for k in ("lower the target range", "recorta tasa", "recorte", "reanuda recortes")
            ):
                if "modera proyección" in text:
                    return "upward_usd", 0.60
                return "downward_usd", 0.68
            if "maintain the target range" in text:
                return "ambiguous", 0.52
            return "ambiguous", 0.45

        if topic == "politica_monetaria_bcch":
            if any(k in text for k in ("recorta tpm", "recortes de tpm", "reducción de la tpm")):
                return "upward_usd", 0.68
            if any(k in text for k in ("alzas de la tpm", "alza de", "máximo del ciclo")):
                return "downward_usd", 0.66
            return "ambiguous", 0.48

        if topic == "cobre_commodities":
            if any(k in text for k in ("cae", "caída", "corrección")):
                return "upward_usd", 0.72
            if any(k in text for k in ("máximos", "alza del cobre", "sube")):
                return "downward_usd", 0.72
            return "ambiguous", 0.45

        if topic == "hacienda_fisco":
            if "venta de dólares" in text or "ventas de dólares" in text:
                return "downward_usd", 0.58
            return "ambiguous", 0.45

        return "ambiguous", 0.40

    @staticmethod
    def _infer_horizon(topic: ExtractionTopic, text: str) -> ImpactHorizon:
        if topic == "intervencion_cambiaria":
            return "short_5d"
        if "minutes of" in text or "schedule" in text or "documento de trabajo" in text:
            return "unclear"
        if topic in {"politica_monetaria_fed", "politica_monetaria_bcch"}:
            return "short_5d"
        if topic == "cobre_commodities":
            return "medium_20d"
        return "unclear"


class OpenAICompatibleLLMExtractor:
    """Extractor LLM para Ollama local o API externa compatible con Chat Completions."""

    backend_name: str = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model_version: str,
        api_key: str | None = None,
        timeout_seconds: float = 25.0,
        cost_per_1m_input_usd: float = 0.0,
        cost_per_1m_output_usd: float = 0.0,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_version = model_version
        self.api_key = api_key or ""
        self.timeout_seconds = timeout_seconds
        self.cost_per_1m_input_usd = cost_per_1m_input_usd
        self.cost_per_1m_output_usd = cost_per_1m_output_usd
        self.sends_to_third_party = not _is_localhost_url(self.base_url)
        self._session = session or requests.Session()

    @classmethod
    def from_env(cls) -> OpenAICompatibleLLMExtractor:
        base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").strip()
        model = os.getenv("LLM_MODEL", "qwen2.5:7b").strip()
        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        return cls(base_url=base_url, model_version=model, api_key=api_key)

    def extract_single(
        self,
        event_row: dict[str, Any],
        *,
        prompt_text: str,
        prompt_version: str,
        prompt_sha256: str,
    ) -> EventExtractionRecord:
        t0 = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body = {
            "model": self.model_version,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": prompt_text},
                {"role": "user", "content": _build_user_message(event_row)},
            ],
        }
        resp = self._session.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=body,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        content = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        cost_usd = (
            in_tok * self.cost_per_1m_input_usd + out_tok * self.cost_per_1m_output_usd
        ) / 1_000_000.0

        parsed = _extract_json_object(content)
        payload = RawLLMExtractionPayload(**parsed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return _assemble_record(
            event_row,
            payload,
            backend_name="local_llm" if not self.sends_to_third_party else self.backend_name,
            model_version=self.model_version,
            prompt_version=prompt_version,
            prompt_sha256=prompt_sha256,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost_usd,
            latency_ms=round(elapsed_ms, 2),
        )


class GeminiAPIExtractor:
    """Extractor LLM oficial vía REST de Google Gemini (JSON estructurado)."""

    backend_name: str = "gemini_api"
    sends_to_third_party: bool = True

    def __init__(
        self,
        *,
        api_key: str,
        model_version: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        request_delay_seconds: float = 0.0,
        cost_per_1m_input_usd: float = 0.0,
        cost_per_1m_output_usd: float = 0.0,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key.strip():
            msg = "Se requiere GEMINI_API_KEY para usar GeminiAPIExtractor."
            raise ValueError(msg)
        self.api_key = api_key.strip()
        self.model_version = model_version.strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.request_delay_seconds = max(0.0, request_delay_seconds)
        self.cost_per_1m_input_usd = cost_per_1m_input_usd
        self.cost_per_1m_output_usd = cost_per_1m_output_usd
        self._session = session or requests.Session()

    @classmethod
    def from_env(cls) -> GeminiAPIExtractor:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        return cls(api_key=key, model_version=model, request_delay_seconds=0.35)

    def extract_single(
        self,
        event_row: dict[str, Any],
        *,
        prompt_text: str,
        prompt_version: str,
        prompt_sha256: str,
    ) -> EventExtractionRecord:
        t0 = time.perf_counter()
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_version}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        body = {
            "systemInstruction": {"parts": [{"text": prompt_text}]},
            "contents": [{"role": "user", "parts": [{"text": _build_user_message(event_row)}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        if self.request_delay_seconds > 0.0:
            time.sleep(self.request_delay_seconds)

        resp: requests.Response | None = None
        for attempt in range(self.max_retries + 1):
            resp = self._session.post(
                endpoint,
                headers=headers,
                json=body,
                timeout=self.timeout_seconds,
            )
            status = getattr(resp, "status_code", 200)
            if status in {429, 503} and attempt < self.max_retries:
                time.sleep(2.0 * (2**attempt))
                continue
            resp.raise_for_status()
            break

        assert resp is not None
        data = resp.json()
        text = str(data["candidates"][0]["content"]["parts"][0]["text"])
        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0))
        cost_usd = (
            in_tok * self.cost_per_1m_input_usd + out_tok * self.cost_per_1m_output_usd
        ) / 1_000_000.0

        parsed = _extract_json_object(text)
        payload = RawLLMExtractionPayload(**parsed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return _assemble_record(
            event_row,
            payload,
            backend_name=self.backend_name,
            model_version=self.model_version,
            prompt_version=prompt_version,
            prompt_sha256=prompt_sha256,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost_usd,
            latency_ms=round(elapsed_ms, 2),
        )


def load_manual_extractions(path: Path) -> dict[str, EventExtractionRecord]:
    """Carga fichas revisadas manualmente (JSONL) indexadas por ``event_id``."""
    if not path.exists():
        return {}
    by_id: dict[str, EventExtractionRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = EventExtractionRecord(**json.loads(raw))
            by_id[rec.event_id] = rec
        except (ValidationError, json.JSONDecodeError, ValueError):
            continue
    return by_id


def load_cached_extractions_from_parquet(
    parquet_path: Path,
    *,
    model_version: str,
    prompt_version: str,
    prompt_sha256: str | None = None,
) -> dict[str, EventExtractionRecord]:
    """Carga fichas previamente extraídas desde Parquet para evitar llamadas repetidas al LLM."""
    if not parquet_path.exists():
        return {}
    try:
        df = pd.read_parquet(parquet_path)
    except (OSError, ValueError):
        return {}
    if df.empty or "event_id" not in df.columns:
        return {}

    by_id: dict[str, EventExtractionRecord] = {}
    for row in df.to_dict(orient="records"):
        if str(row.get("model_version", "")) != model_version:
            continue
        if str(row.get("prompt_version", "")) != prompt_version:
            continue
        if prompt_sha256 is not None and str(row.get("prompt_sha256", "")) != prompt_sha256:
            continue

        raw_entities = row.get("entities", "")
        if isinstance(raw_entities, str):
            entities = tuple(e.strip() for e in raw_entities.split("|") if e.strip())
        elif isinstance(raw_entities, (list, tuple)):
            entities = tuple(str(e).strip() for e in raw_entities if str(e).strip())
        else:
            entities = ()

        avail_raw = row.get("available_at")
        if isinstance(avail_raw, datetime):
            avail_dt = avail_raw
        else:
            try:
                avail_dt = datetime.fromisoformat(str(avail_raw).replace("Z", "+00:00"))
            except ValueError:
                continue

        try:
            rec = EventExtractionRecord(
                event_id=str(row["event_id"]),
                source_url=str(row["source_url"]),
                published_at=str(row["published_at"]),
                available_at=avail_dt,
                topic=row["topic"],
                entities=entities,
                direction_hypothesis=row["direction_hypothesis"],
                horizon=row["horizon"],
                evidence_span=str(row.get("evidence_span") or ""),
                confidence=float(row["confidence"]),
                model_version=str(row["model_version"]),
                prompt_version=str(row["prompt_version"]),
                review_status=row.get("review_status", "unreviewed"),
                extractor_backend=str(row.get("extractor_backend", "local_rule_baseline")),
                prompt_sha256=str(row.get("prompt_sha256", "")),
                input_tokens=int(row.get("input_tokens", 0) or 0),
                output_tokens=int(row.get("output_tokens", 0) or 0),
                estimated_cost_usd=float(row.get("estimated_cost_usd", 0.0) or 0.0),
                latency_ms=float(row.get("latency_ms", 0.0) or 0.0),
            )
            by_id[rec.event_id] = rec
        except (ValidationError, KeyError, TypeError, ValueError):
            continue
    return by_id


def run_extraction_batch(
    events_df: pd.DataFrame,
    *,
    extractor: BaseEventExtractor,
    prompt_text: str,
    prompt_version: str,
    prompt_sha256: str,
    allowed_third_party_sources: Iterable[str] = (),
    manual_overrides: dict[str, EventExtractionRecord] | None = None,
    cached_extractions: Mapping[str, EventExtractionRecord] | None = None,
    skip_event_ids: Iterable[str] = (),
    max_batch_size: int | None = None,
    max_cost_usd: float | None = None,
) -> ExtractionBatchResult:
    """Ejecuta extracción por lotes con caché incremental, licencias y tope de coste."""
    allowed_set = set(allowed_third_party_sources)
    overrides = manual_overrides or {}
    cached_map = cached_extractions or {}
    skip_set = {str(eid) for eid in skip_event_ids}

    records: list[EventExtractionRecord] = []
    errors: list[ExtractionErrorRecord] = []
    seen_ids: set[str] = set()
    skipped_license = 0
    reused_cached = 0
    total_in = 0
    total_out = 0
    total_cost = 0.0
    latencies: list[float] = []
    attempted = 0
    third_party_calls = 0

    rows = events_df.to_dict(orient="records")

    for row in rows:
        event_id = str(row["event_id"])
        if event_id in seen_ids or event_id in skip_set:
            continue
        seen_ids.add(event_id)

        # Si existe ficha revisada manualmente, preservarla con prioridad
        if event_id in overrides:
            rec = overrides[event_id]
            records.append(rec)
            attempted += 1
            continue

        # Reutilizar extracción previa del mismo modelo y prompt sin gastar cuota API
        if event_id in cached_map:
            rec = cached_map[event_id]
            records.append(rec)
            reused_cached += 1
            attempted += 1
            continue

        source_id = str(row.get("source_id", ""))
        if extractor.sends_to_third_party and source_id not in allowed_set:
            skipped_license += 1
            errors.append(
                ExtractionErrorRecord(
                    event_id=event_id,
                    backend=extractor.backend_name,
                    model_version=extractor.model_version,
                    prompt_version=prompt_version,
                    error_type="license_blocked",
                    error_message=(
                        f"Fuente '{source_id}' no autorizada para envío a LLM de terceros."
                    ),
                    logged_at_utc=datetime.now(UTC),
                )
            )
            continue

        if (
            max_batch_size is not None
            and extractor.sends_to_third_party
            and third_party_calls >= max_batch_size
        ):
            continue

        if max_cost_usd is not None and total_cost >= max_cost_usd:
            errors.append(
                ExtractionErrorRecord(
                    event_id=event_id,
                    backend=extractor.backend_name,
                    model_version=extractor.model_version,
                    prompt_version=prompt_version,
                    error_type="budget_exceeded",
                    error_message=f"Tope de presupuesto alcanzado (${max_cost_usd:.2f} USD).",
                    logged_at_utc=datetime.now(UTC),
                )
            )
            continue

        attempted += 1
        if extractor.sends_to_third_party:
            third_party_calls += 1
        try:
            rec = extractor.extract_single(
                row,
                prompt_text=prompt_text,
                prompt_version=prompt_version,
                prompt_sha256=prompt_sha256,
            )
            records.append(rec)
            total_in += rec.input_tokens
            total_out += rec.output_tokens
            total_cost += rec.estimated_cost_usd
            latencies.append(rec.latency_ms)
        except requests.RequestException as exc:
            errors.append(
                ExtractionErrorRecord(
                    event_id=event_id,
                    backend=extractor.backend_name,
                    model_version=extractor.model_version,
                    prompt_version=prompt_version,
                    error_type="api_error",
                    error_message=str(exc),
                    logged_at_utc=datetime.now(UTC),
                )
            )
        except ValidationError as exc:
            errors.append(
                ExtractionErrorRecord(
                    event_id=event_id,
                    backend=extractor.backend_name,
                    model_version=extractor.model_version,
                    prompt_version=prompt_version,
                    error_type="validation_error",
                    error_message=str(exc)[:300],
                    logged_at_utc=datetime.now(UTC),
                )
            )
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            errors.append(
                ExtractionErrorRecord(
                    event_id=event_id,
                    backend=extractor.backend_name,
                    model_version=extractor.model_version,
                    prompt_version=prompt_version,
                    error_type="json_parse_error",
                    error_message=str(exc)[:300],
                    logged_at_utc=datetime.now(UTC),
                )
            )

    avg_lat = float(sum(latencies) / len(latencies)) if latencies else 0.0
    return ExtractionBatchResult(
        records=tuple(records),
        errors=tuple(errors),
        backend_name=extractor.backend_name,
        model_version=extractor.model_version,
        prompt_version=prompt_version,
        prompt_sha256=prompt_sha256,
        total_attempted=attempted,
        succeeded=len(records),
        failed=sum(1 for e in errors if e.error_type != "license_blocked"),
        skipped_license=skipped_license,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_cost_usd=round(total_cost, 6),
        avg_latency_ms=round(avg_lat, 2),
        reused_cached=reused_cached,
    )


def extractions_to_dataframe(records: Sequence[EventExtractionRecord]) -> pd.DataFrame:
    """Convierte fichas ``EventExtractionRecord`` a DataFrame serializable."""
    if not records:
        return pd.DataFrame(
            columns=[
                "event_id",
                "source_url",
                "published_at",
                "available_at",
                "topic",
                "entities",
                "direction_hypothesis",
                "horizon",
                "evidence_span",
                "confidence",
                "model_version",
                "prompt_version",
                "review_status",
                "extractor_backend",
                "prompt_sha256",
                "input_tokens",
                "output_tokens",
                "estimated_cost_usd",
                "latency_ms",
            ]
        )

    return pd.DataFrame(
        [
            {
                "event_id": r.event_id,
                "source_url": r.source_url,
                "published_at": r.published_at,
                "available_at": r.available_at.isoformat(),
                "topic": r.topic,
                "entities": ", ".join(r.entities),
                "direction_hypothesis": r.direction_hypothesis,
                "horizon": r.horizon,
                "evidence_span": r.evidence_span,
                "confidence": r.confidence,
                "model_version": r.model_version,
                "prompt_version": r.prompt_version,
                "review_status": r.review_status,
                "extractor_backend": r.extractor_backend,
                "prompt_sha256": r.prompt_sha256,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "estimated_cost_usd": r.estimated_cost_usd,
                "latency_ms": r.latency_ms,
            }
            for r in records
        ]
    )
