"""Registro prospectivo congelado (append-only) para evaluación sin conocimiento posterior.

Según la sección 9 del roadmap: los modelos de lenguaje pueden contener conocimiento
posterior al periodo histórico, por lo que una prueba retrospectiva no demuestra
disponibilidad real de la señal. Este módulo permite congelar y sellar con hash SHA-256
las características extraídas **en el día**, antes de que maduren los precios futuros.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

from radar_dolar.news.availability import map_cutoff_date_to_obs_index
from radar_dolar.news.extraction import (
    DirectionHypothesis,
    EventExtractionRecord,
    ExtractionTopic,
    ImpactHorizon,
)

DEFAULT_PROSPECTIVE_LEDGER_PATH = Path("artifacts/prospective_ledger/frozen_extractions.jsonl")


class FrozenLedgerEntry(BaseModel):
    """Entrada sellada del registro prospectivo congelada antes del resultado futuro."""

    model_config = ConfigDict(frozen=True)

    frozen_at_utc: datetime
    frozen_cutoff_date: date
    event_id: str
    source_url: str
    available_cutoff_date: date
    topic: ExtractionTopic
    direction_hypothesis: DirectionHypothesis
    horizon: ImpactHorizon
    confidence: float
    model_version: str
    prompt_version: str
    prompt_sha256: str
    record_sha256: str


def _compute_record_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_prospective_ledger(
    ledger_path: Path = DEFAULT_PROSPECTIVE_LEDGER_PATH,
) -> list[FrozenLedgerEntry]:
    """Carga entradas previamente congeladas del ledger append-only."""
    if not ledger_path.exists():
        return []
    entries: list[FrozenLedgerEntry] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            entries.append(FrozenLedgerEntry(**json.loads(raw)))
        except (ValidationError, json.JSONDecodeError, ValueError):
            continue
    return entries


def load_frozen_event_ids(
    ledger_path: Path = DEFAULT_PROSPECTIVE_LEDGER_PATH,
    *,
    model_version: str | None = None,
    prompt_version: str | None = None,
    prompt_sha256: str | None = None,
) -> set[str]:
    """Retorna el conjunto de ``event_id`` ya congelados para el modelo y prompt dados."""
    entries = load_prospective_ledger(ledger_path)
    matched: set[str] = set()
    for entry in entries:
        if model_version is not None and entry.model_version != model_version:
            continue
        if prompt_version is not None and entry.prompt_version != prompt_version:
            continue
        if prompt_sha256 is not None and entry.prompt_sha256 != prompt_sha256:
            continue
        matched.add(entry.event_id)
    return matched


def freeze_prospective_extractions(
    records: Sequence[EventExtractionRecord],
    *,
    cutoff_date: date,
    available_dates_by_event: dict[str, date] | None = None,
    ledger_path: Path = DEFAULT_PROSPECTIVE_LEDGER_PATH,
    frozen_at_utc: datetime | None = None,
) -> tuple[int, int]:
    """Congela de forma append-only extracciones aún no registradas en el ledger.

    Retorna ``(nuevas_congeladas, total_en_ledger)``. Nunca sobrescribe ni altera
    entradas congeladas anteriormente.
    """
    now_utc = (frozen_at_utc or datetime.now(UTC)).astimezone(UTC)
    existing = load_prospective_ledger(ledger_path)
    seen_keys = {(e.event_id, e.model_version, e.prompt_version) for e in existing}

    new_entries: list[FrozenLedgerEntry] = []
    avail_map = available_dates_by_event or {}

    for rec in records:
        key = (rec.event_id, rec.model_version, rec.prompt_version)
        if key in seen_keys:
            continue
        avail_date = avail_map.get(rec.event_id, rec.available_at.date())
        core_payload = {
            "frozen_cutoff_date": cutoff_date.isoformat(),
            "event_id": rec.event_id,
            "source_url": rec.source_url,
            "available_cutoff_date": avail_date.isoformat(),
            "topic": rec.topic,
            "direction_hypothesis": rec.direction_hypothesis,
            "horizon": rec.horizon,
            "confidence": rec.confidence,
            "model_version": rec.model_version,
            "prompt_version": rec.prompt_version,
            "prompt_sha256": rec.prompt_sha256,
        }
        entry = FrozenLedgerEntry(
            frozen_at_utc=now_utc,
            frozen_cutoff_date=cutoff_date,
            event_id=rec.event_id,
            source_url=rec.source_url,
            available_cutoff_date=avail_date,
            topic=rec.topic,
            direction_hypothesis=rec.direction_hypothesis,
            horizon=rec.horizon,
            confidence=rec.confidence,
            model_version=rec.model_version,
            prompt_version=rec.prompt_version,
            prompt_sha256=rec.prompt_sha256,
            record_sha256=_compute_record_hash(core_payload),
        )
        new_entries.append(entry)
        seen_keys.add(key)

    if new_entries:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            for entry in new_entries:
                fh.write(entry.model_dump_json() + "\n")

    return len(new_entries), len(existing) + len(new_entries)


def evaluate_prospective_ledger(
    entries: Sequence[FrozenLedgerEntry],
    series_df: pd.DataFrame,
    *,
    horizon_obs: int = 5,
) -> pd.DataFrame:
    """Evalúa entradas congeladas solo frente a retornos posteriores a ``frozen_cutoff_date``."""
    if not entries:
        return pd.DataFrame(
            columns=[
                "event_id",
                "frozen_cutoff_date",
                "direction_hypothesis",
                "model_version",
                "prompt_version",
                "status",
                "anchor_obs_date",
                "target_obs_date",
                "realized_return_pct",
                "direction_hit",
                "record_sha256",
            ]
        )

    obs_dates: np.ndarray = np.array([], dtype=object)
    prices: np.ndarray = np.array([], dtype=float)
    if not series_df.empty:
        work = series_df[["observation_date", "value"]].copy()
        work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
        work = (
            work.drop_duplicates(subset=["observation_date"], keep="last")
            .sort_values("observation_date")
            .reset_index(drop=True)
        )
        obs_dates = work["observation_date"].to_numpy()
        prices = work["value"].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    for entry in entries:
        idx = map_cutoff_date_to_obs_index(entry.frozen_cutoff_date, obs_dates)
        if idx is None or (idx + horizon_obs) >= len(prices):
            rows.append(
                {
                    "event_id": entry.event_id,
                    "frozen_cutoff_date": entry.frozen_cutoff_date,
                    "direction_hypothesis": entry.direction_hypothesis,
                    "model_version": entry.model_version,
                    "prompt_version": entry.prompt_version,
                    "status": "pendiente_maduracion",
                    "anchor_obs_date": obs_dates[idx] if idx is not None else None,
                    "target_obs_date": None,
                    "realized_return_pct": float("nan"),
                    "direction_hit": None,
                    "record_sha256": entry.record_sha256[:12],
                }
            )
            continue

        ret_pct = ((float(prices[idx + horizon_obs]) / float(prices[idx])) - 1.0) * 100.0
        hit: bool | None = None
        if entry.direction_hypothesis == "upward_usd":
            hit = ret_pct > 0.0
        elif entry.direction_hypothesis == "downward_usd":
            hit = ret_pct < 0.0

        rows.append(
            {
                "event_id": entry.event_id,
                "frozen_cutoff_date": entry.frozen_cutoff_date,
                "direction_hypothesis": entry.direction_hypothesis,
                "model_version": entry.model_version,
                "prompt_version": entry.prompt_version,
                "status": "madurado_prospectivo",
                "anchor_obs_date": obs_dates[idx],
                "target_obs_date": obs_dates[idx + horizon_obs],
                "realized_return_pct": ret_pct,
                "direction_hit": hit,
                "record_sha256": entry.record_sha256[:12],
            }
        )

    return pd.DataFrame(rows)
