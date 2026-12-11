"""Registros auditables de ejecuciones, correcciones de datos e impacto comunitario."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

DEFAULT_RUN_HISTORY_PATH = Path("artifacts/ops/run_history.jsonl")
DEFAULT_DATA_CORRECTIONS_PATH = Path("artifacts/ops/data_corrections.jsonl")
DEFAULT_COMMUNITY_IMPACT_PATH = Path("artifacts/ops/community_impact.json")

StepStatus = Literal["ok", "skipped", "warning", "error"]
RunOverallStatus = Literal["success", "partial", "failed", "skipped"]


class StepOutcomeRecord(BaseModel):
    """Resultado individual de un paso dentro del pipeline operativo."""

    model_config = ConfigDict(frozen=True)

    step: str
    status: StepStatus
    duration_seconds: float = Field(ge=0.0)
    message: str
    error_detail: str | None = None


class PipelineRunRecord(BaseModel):
    """Registro append-only de una ejecución del pipeline programado o manual."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    started_at_utc: datetime
    finished_at_utc: datetime
    started_at_santiago: str
    trigger: str = "manual"
    overall_status: RunOverallStatus
    duration_seconds: float = Field(ge=0.0)
    data_version: str | None = None
    latest_bcch_date: date | None = None
    newly_frozen_forecasts: int = Field(default=0, ge=0)
    total_ledger_entries: int = Field(default=0, ge=0)
    matured_ledger_entries: int = Field(default=0, ge=0)
    steps: list[StepOutcomeRecord] = Field(default_factory=list)
    notes: str | None = None


class DataCorrectionRecord(BaseModel):
    """Registro público y auditable de una corrección de datos (nunca silenciosa)."""

    model_config = ConfigDict(frozen=True)

    correction_id: str
    reported_at_utc: datetime
    affected_source: str
    affected_dates: str
    reason: str
    action_taken: str
    impact_on_published_artifacts: str
    issue_url: str | None = None
    resolved_by: str


class LearningNote(BaseModel):
    """Aprendizaje público (incluyendo resultados negativos) documentado por ciclo."""

    model_config = ConfigDict(frozen=True)

    date_published: date
    stage: str
    finding_type: Literal["positivo", "negativo", "metodologico", "operativo"]
    summary: str
    reference_doc: str | None = None


class CommunityImpactState(BaseModel):
    """Estado transparente de métricas de impacto (sin telemetría oculta ni PII)."""

    model_config = ConfigDict(frozen=True)

    cycle_name: str = "Ciclo 1 (lanzamiento comunitario)"
    updated_at_date: date
    telemetry_policy: str = (
        "Sin analítica oculta ni captura de datos personales (PII). "
        "Toda retroalimentación o registro de uso se recopila únicamente con "
        "consentimiento explícito y se publica de forma agregada."
    )
    interviews_completed: int = Field(default=0, ge=0)
    interviews_target: int = Field(default=5, ge=1)
    simulator_testers_completed: int = Field(default=0, ge=0)
    simulator_testers_target: int = Field(default=10, ge=1)
    technical_contributions_completed: int = Field(default=0, ge=0)
    technical_contributions_target: int = Field(default=3, ge=1)
    published_learnings: list[LearningNote] = Field(default_factory=list)


def append_run_record(
    record: PipelineRunRecord,
    run_history_path: Path = DEFAULT_RUN_HISTORY_PATH,
) -> Path:
    """Agrega un registro de corrida al historial append-only JSONL."""
    run_history_path.parent.mkdir(parents=True, exist_ok=True)
    with run_history_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")
    return run_history_path


def load_run_history(
    run_history_path: Path = DEFAULT_RUN_HISTORY_PATH,
) -> list[PipelineRunRecord]:
    """Carga el historial de corridas del pipeline operativo."""
    if not run_history_path.exists():
        return []
    records: list[PipelineRunRecord] = []
    for line in run_history_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            records.append(PipelineRunRecord(**json.loads(raw)))
        except (ValidationError, json.JSONDecodeError, ValueError):
            continue
    return records


def run_history_to_dataframe(records: list[PipelineRunRecord]) -> pd.DataFrame:
    """Convierte el historial de corridas en DataFrame ordenado descendente."""
    columns = [
        "run_id",
        "started_at_santiago",
        "trigger",
        "overall_status",
        "duration_seconds",
        "latest_bcch_date",
        "data_version",
        "newly_frozen_forecasts",
        "matured_ledger_entries",
        "errors",
    ]
    if not records:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for rec in records:
        error_steps = [
            f"{s.step}: {s.error_detail or s.message}" for s in rec.steps if s.status == "error"
        ]
        rows.append(
            {
                "run_id": rec.run_id,
                "started_at_santiago": rec.started_at_santiago,
                "trigger": rec.trigger,
                "overall_status": rec.overall_status,
                "duration_seconds": round(rec.duration_seconds, 2),
                "latest_bcch_date": rec.latest_bcch_date.isoformat()
                if rec.latest_bcch_date
                else "n/d",
                "data_version": rec.data_version or "n/d",
                "newly_frozen_forecasts": rec.newly_frozen_forecasts,
                "matured_ledger_entries": rec.matured_ledger_entries,
                "errors": " | ".join(error_steps) if error_steps else "—",
            }
        )
    return pd.DataFrame(rows, columns=columns).iloc[::-1].reset_index(drop=True)


def load_data_corrections(
    corrections_path: Path = DEFAULT_DATA_CORRECTIONS_PATH,
) -> list[DataCorrectionRecord]:
    """Carga el registro público de correcciones de datos."""
    if not corrections_path.exists():
        return []
    records: list[DataCorrectionRecord] = []
    for line in corrections_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            records.append(DataCorrectionRecord(**json.loads(raw)))
        except (ValidationError, json.JSONDecodeError, ValueError):
            continue
    return records


def append_data_correction(
    record: DataCorrectionRecord,
    corrections_path: Path = DEFAULT_DATA_CORRECTIONS_PATH,
) -> Path:
    """Agrega una entrada auditable al registro público de correcciones de datos."""
    corrections_path.parent.mkdir(parents=True, exist_ok=True)
    with corrections_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")
    return corrections_path


def default_community_impact_state(today: date | None = None) -> CommunityImpactState:
    """Construye el estado inicial transparente del primer ciclo comunitario."""
    ref_date = today or datetime.now(UTC).date()
    return CommunityImpactState(
        updated_at_date=ref_date,
        published_learnings=[
            LearningNote(
                date_published=date(2026, 12, 8),
                stage="Etapa 3 — Pronósticos probabilísticos",
                finding_type="negativo",
                summary=(
                    "LightGBM cuantílico no superó consistentemente al benchmark "
                    "Nivel sin cambio (RW) en todos los horizontes; se reportó "
                    "abiertamente y se conservó GARCH(1,1)-t / RW como referencia base."
                ),
                reference_doc="docs/metodologia_pronostico.md",
            ),
            LearningNote(
                date_published=date(2026, 12, 10),
                stage="Etapa 5 — Ablation LLM",
                finding_type="metodologico",
                summary=(
                    "Los resultados retrospectivos con LLMs están expuestos a conocimiento "
                    "posterior; se congeló un registro prospectivo SHA-256 para validar "
                    "la hipótesis «¿aportan las noticias?» estrictamente fuera de muestra."
                ),
                reference_doc="docs/metodologia_llm.md",
            ),
            LearningNote(
                date_published=date(2026, 12, 10),
                stage="Etapa 6 — Laboratorio de escenarios",
                finding_type="positivo",
                summary=(
                    "Los modelos condicionales con cobre refinado BML y Dólar Global G6 "
                    "(paridades oficiales BCCh F072) reducen incertidumbre condicional dentro "
                    "del soporte histórico 2D; se bloqueó la extrapolación fuera del soporte."
                ),
                reference_doc="docs/metodologia_escenarios.md",
            ),
        ],
    )


def load_community_impact(
    impact_path: Path = DEFAULT_COMMUNITY_IMPACT_PATH,
) -> CommunityImpactState:
    """Carga el registro de impacto comunitario o retorna el estado inicial."""
    if not impact_path.exists():
        return default_community_impact_state()
    try:
        raw = json.loads(impact_path.read_text(encoding="utf-8"))
        return CommunityImpactState(**raw)
    except (OSError, json.JSONDecodeError, ValidationError, ValueError):
        return default_community_impact_state()


def save_community_impact(
    state: CommunityImpactState,
    impact_path: Path = DEFAULT_COMMUNITY_IMPACT_PATH,
) -> Path:
    """Guarda de forma atómica el estado de impacto comunitario."""
    impact_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = impact_path.with_suffix(".json.tmp")
    tmp_path.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(impact_path)
    return impact_path
