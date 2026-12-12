"""Evaluación de frescura, antigüedad en días hábiles y salud operativa del sistema."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from radar_dolar.config import DEFAULT_TIMEZONE
from radar_dolar.news.prospective_ledger import (
    DEFAULT_PROSPECTIVE_LEDGER_PATH,
    load_prospective_ledger,
)
from radar_dolar.ops.config import OpsConfig, load_ops_config
from radar_dolar.ops.forecast_ledger import (
    DEFAULT_FORECAST_LEDGER_EVAL_PATH,
    DEFAULT_FORECAST_LEDGER_PATH,
    load_forecast_ledger,
    load_forecast_ledger_eval,
    verify_forecast_ledger_integrity,
)
from radar_dolar.ops.run_log import (
    DEFAULT_RUN_HISTORY_PATH,
    load_run_history,
)

HealthState = Literal["healthy", "warning", "stale", "missing"]
DEFAULT_HEALTH_STATUS_PATH = Path("artifacts/ops/health_status.json")


def current_santiago_date(timezone: str = DEFAULT_TIMEZONE) -> date:
    """Retorna la fecha calendario actual en ``America/Santiago``."""
    return datetime.now(ZoneInfo(timezone)).date()


def count_business_days_between(start_date: date, end_date: date) -> int:
    """Cuenta días hábiles (lunes–viernes) estrictamente posteriores a ``start_date``."""
    if end_date <= start_date:
        return 0
    count = 0
    cursor = start_date + timedelta(days=1)
    while cursor <= end_date:
        if cursor.weekday() < 5:
            count += 1
        cursor += timedelta(days=1)
    return count


def _parse_iso_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "n/d"}:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


class ForecastFreshnessDecision(BaseModel):
    """Resultado de la compuerta de frescura para pronósticos operativos vigentes."""

    model_config = ConfigDict(frozen=True)

    status: HealthState
    latest_cutoff_date: date | None = None
    reference_date: date
    age_calendar_days: int | None = None
    age_business_days: int | None = None
    warning_age_business_days: int
    max_age_business_days: int
    operational_forecasts_enabled: bool
    reason: str


class ComponentHealth(BaseModel):
    """Estado individual de un componente o artefacto del sistema."""

    model_config = ConfigDict(frozen=True)

    component_id: str
    label: str
    stage: str
    status: HealthState
    latest_date: date | None = None
    age_business_days: int | None = None
    age_calendar_days: int | None = None
    data_version: str | None = None
    generated_at_santiago: str | None = None
    max_allowed_business_days: int | None = None
    detail: str


class SystemHealthSnapshot(BaseModel):
    """Foto consolidada de la salud operativa de Radar de shocks USD/CLP."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = 1
    checked_at_utc: datetime
    checked_at_santiago: str
    reference_date_santiago: date
    overall_status: HealthState
    operational_forecasts_enabled: bool
    degradation_reason: str | None = None
    latest_valid_bcch_date: date | None = None
    forecast_freshness: ForecastFreshnessDecision
    components: list[ComponentHealth] = Field(default_factory=list)
    forecast_ledger_total: int = 0
    forecast_ledger_matured: int = 0
    forecast_ledger_pending: int = 0
    forecast_ledger_intact: bool = True
    extractions_ledger_total: int = 0
    recent_runs_count: int = 0
    recent_success_rate_pct: float | None = None


def evaluate_forecast_freshness(
    latest_cutoff_date: date | str | None,
    *,
    config: OpsConfig | None = None,
    reference_date: date | None = None,
    load_mode: str = "precomputed",
) -> ForecastFreshnessDecision:
    """Evalúa si los pronósticos operativos vigentes cumplen la política de frescura.

    Según la Sección 11 del roadmap: si falla la actualización o la antigüedad excede
    ``max_forecast_age_business_days``, se preserva la última fecha válida pero se
    **desactivan los pronósticos que requieren información reciente**.
    """
    cfg = config or load_ops_config()
    ref_date = reference_date or current_santiago_date(cfg.timezone)
    cutoff_dt = _parse_iso_date(latest_cutoff_date)

    if cutoff_dt is None:
        return ForecastFreshnessDecision(
            status="missing",
            latest_cutoff_date=None,
            reference_date=ref_date,
            age_calendar_days=None,
            age_business_days=None,
            warning_age_business_days=cfg.warning_age_business_days,
            max_age_business_days=cfg.max_forecast_age_business_days,
            operational_forecasts_enabled=False,
            reason=(
                "No existe una fecha de corte válida en el manifiesto de pronósticos; "
                "los pronósticos operativos vigentes permanecen desactivados."
            ),
        )

    age_cal = max(0, (ref_date - cutoff_dt).days)
    age_bus = count_business_days_between(cutoff_dt, ref_date)

    if age_bus > cfg.max_forecast_age_business_days:
        return ForecastFreshnessDecision(
            status="stale",
            latest_cutoff_date=cutoff_dt,
            reference_date=ref_date,
            age_calendar_days=age_cal,
            age_business_days=age_bus,
            warning_age_business_days=cfg.warning_age_business_days,
            max_age_business_days=cfg.max_forecast_age_business_days,
            operational_forecasts_enabled=False,
            reason=(
                f"Última fecha válida: {cutoff_dt.isoformat()} ({age_bus} días hábiles de "
                f"antigüedad; límite operativo: {cfg.max_forecast_age_business_days} días "
                "hábiles). Los pronósticos vigentes y probabilidades operativas se desactivaron "
                "hasta completar una actualización válida; el backtest histórico sigue disponible."
            ),
        )

    if age_bus > cfg.warning_age_business_days or load_mode == "cached_fallback":
        return ForecastFreshnessDecision(
            status="warning",
            latest_cutoff_date=cutoff_dt,
            reference_date=ref_date,
            age_calendar_days=age_cal,
            age_business_days=age_bus,
            warning_age_business_days=cfg.warning_age_business_days,
            max_age_business_days=cfg.max_forecast_age_business_days,
            operational_forecasts_enabled=True,
            reason=(
                f"Última fecha válida: {cutoff_dt.isoformat()} ({age_bus} días hábiles de "
                f"antigüedad; umbral de aviso: {cfg.warning_age_business_days} días hábiles). "
                "Pronósticos operativos activos con aviso de frescura."
            ),
        )

    return ForecastFreshnessDecision(
        status="healthy",
        latest_cutoff_date=cutoff_dt,
        reference_date=ref_date,
        age_calendar_days=age_cal,
        age_business_days=age_bus,
        warning_age_business_days=cfg.warning_age_business_days,
        max_age_business_days=cfg.max_forecast_age_business_days,
        operational_forecasts_enabled=True,
        reason=(
            f"Datos vigentes al corte {cutoff_dt.isoformat()} ({age_bus} días hábiles de "
            f"antigüedad; dentro del límite de {cfg.max_forecast_age_business_days} días hábiles)."
        ),
    )


def _classify_component_age(
    latest_dt: date | None,
    *,
    ref_date: date,
    warning_bus_days: int,
    max_bus_days: int,
) -> tuple[HealthState, int | None, int | None]:
    if latest_dt is None:
        return "missing", None, None
    age_cal = max(0, (ref_date - latest_dt).days)
    age_bus = count_business_days_between(latest_dt, ref_date)
    if age_bus > max_bus_days:
        return "stale", age_bus, age_cal
    if age_bus > warning_bus_days:
        return "warning", age_bus, age_cal
    return "healthy", age_bus, age_cal


def _inspect_manifest_component(
    *,
    component_id: str,
    label: str,
    stage: str,
    manifest_path: Path,
    date_keys: tuple[str, ...],
    ref_date: date,
    warning_bus_days: int,
    max_bus_days: int,
) -> ComponentHealth:
    manifest = _read_json_safe(manifest_path)
    if manifest is None:
        return ComponentHealth(
            component_id=component_id,
            label=label,
            stage=stage,
            status="missing",
            max_allowed_business_days=max_bus_days,
            detail=f"No se encontró manifiesto en `{manifest_path.as_posix()}`.",
        )

    latest_dt: date | None = None
    for key in date_keys:
        latest_dt = _parse_iso_date(manifest.get(key))
        if latest_dt is not None:
            break
    if latest_dt is None:
        latest_dt = _parse_iso_date(manifest.get("generated_at_santiago"))

    status, age_bus, age_cal = _classify_component_age(
        latest_dt,
        ref_date=ref_date,
        warning_bus_days=warning_bus_days,
        max_bus_days=max_bus_days,
    )
    gen_stgo = manifest.get("generated_at_santiago")
    detail = (
        f"Corte `{latest_dt.isoformat()}` · edad {age_bus} días hábiles."
        if latest_dt is not None
        else "Manifiesto presente sin fecha de corte explícita."
    )
    return ComponentHealth(
        component_id=component_id,
        label=label,
        stage=stage,
        status=status,
        latest_date=latest_dt,
        age_business_days=age_bus,
        age_calendar_days=age_cal,
        data_version=str(manifest.get("data_version")) if manifest.get("data_version") else None,
        generated_at_santiago=str(gen_stgo)[:19] if gen_stgo else None,
        max_allowed_business_days=max_bus_days,
        detail=detail,
    )


def collect_system_health(
    *,
    root_dir: Path = Path("."),
    config: OpsConfig | None = None,
    reference_date: date | None = None,
    checked_at_utc: datetime | None = None,
) -> SystemHealthSnapshot:
    """Inspecciona manifiestos, series, eventos y ledgers para generar el estado global."""
    cfg = config or load_ops_config(root_dir / "configs" / "ops_v1.toml")
    now_utc = (checked_at_utc or datetime.now(UTC)).astimezone(UTC)
    now_local = now_utc.astimezone(ZoneInfo(cfg.timezone))
    ref_date = reference_date or now_local.date()

    # 1. Serie oficial BCCh (local procesada o respaldo vía manifiestos versionados)
    bcch_meta = _read_json_safe(root_dir / "data" / "processed" / "usd_clp_observed_metadata.json")
    bcch_latest_dt = _parse_iso_date(bcch_meta.get("max_date")) if bcch_meta else None
    bcch_version = str(bcch_meta.get("version")) if bcch_meta and bcch_meta.get("version") else None
    bcch_gen = (
        str(bcch_meta.get("retrieved_at_santiago"))[:19]
        if bcch_meta and bcch_meta.get("retrieved_at_santiago")
        else None
    )

    # Inspección de artefactos versionados
    forecast_comp = _inspect_manifest_component(
        component_id="forecast_v1",
        label="Pronósticos probabilísticos y alertas",
        stage="Etapa 3",
        manifest_path=root_dir / "artifacts" / "forecast_v1" / "manifest.json",
        date_keys=("latest_cutoff_date",),
        ref_date=ref_date,
        warning_bus_days=cfg.warning_age_business_days,
        max_bus_days=cfg.max_forecast_age_business_days,
    )
    scenarios_comp = _inspect_manifest_component(
        component_id="scenarios_v1",
        label="Laboratorio de escenarios (Cobre + USDG)",
        stage="Etapa 6",
        manifest_path=root_dir / "artifacts" / "scenarios_v1" / "manifest.json",
        date_keys=("latest_cutoff_date",),
        ref_date=ref_date,
        warning_bus_days=cfg.max_forecast_age_business_days,
        max_bus_days=cfg.max_secondary_artifact_age_business_days,
    )
    tournament_comp = _inspect_manifest_component(
        component_id="tournament_v1",
        label="Torneo de benchmarks",
        stage="Etapa 2",
        manifest_path=root_dir / "artifacts" / "tournament_v1" / "manifest.json",
        date_keys=("latest_cutoff_date", "generated_at_santiago"),
        ref_date=ref_date,
        warning_bus_days=cfg.max_forecast_age_business_days,
        max_bus_days=cfg.max_secondary_artifact_age_business_days,
    )
    ablation_comp = _inspect_manifest_component(
        component_id="ablation_v1",
        label="Ablation noticias LLM",
        stage="Etapa 5",
        manifest_path=root_dir / "artifacts" / "ablation_v1" / "manifest.json",
        date_keys=("latest_series_date", "generated_at_santiago"),
        ref_date=ref_date,
        warning_bus_days=cfg.max_forecast_age_business_days,
        max_bus_days=cfg.max_secondary_artifact_age_business_days,
    )

    # Si no hay Parquet local procesado (ej. en Streamlit Cloud), inferir última fecha BCCh
    # desde el máximo corte de los artefactos versionados más recientes.
    bcch_source_note = "Parquet local procesado (`data/processed/usd_clp_observed.parquet`)."
    if bcch_latest_dt is None:
        candidate_dates = [
            c.latest_date
            for c in (forecast_comp, scenarios_comp, ablation_comp, tournament_comp)
            if c.latest_date is not None
        ]
        if candidate_dates:
            bcch_latest_dt = max(candidate_dates)
            bcch_source_note = "Inferida desde el último corte de artefactos versionados."
            for c in (scenarios_comp, forecast_comp, ablation_comp):
                if c.latest_date == bcch_latest_dt and c.data_version:
                    bcch_version = c.data_version
                    bcch_gen = c.generated_at_santiago
                    break

    bcch_status, bcch_age_bus, bcch_age_cal = _classify_component_age(
        bcch_latest_dt,
        ref_date=ref_date,
        warning_bus_days=cfg.warning_age_business_days,
        max_bus_days=cfg.max_forecast_age_business_days,
    )
    bcch_comp = ComponentHealth(
        component_id="bcch_usd_clp",
        label="Serie oficial BCCh (F073.TCO.PRE.Z.D)",
        stage="Etapas 0–1",
        status=bcch_status,
        latest_date=bcch_latest_dt,
        age_business_days=bcch_age_bus,
        age_calendar_days=bcch_age_cal,
        data_version=bcch_version,
        generated_at_santiago=bcch_gen,
        max_allowed_business_days=cfg.max_forecast_age_business_days,
        detail=(
            f"Último dato `{bcch_latest_dt.isoformat()}` ({bcch_age_bus} días hábiles). "
            f"{bcch_source_note}"
            if bcch_latest_dt is not None
            else "No existe snapshot procesado ni artefacto con fecha BCCh válida."
        ),
    )

    # Corpus de eventos (Etapa 4)
    events_path = root_dir / "data" / "events" / "curated_events.jsonl"
    if events_path.exists():
        n_events = sum(
            1 for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
        events_comp = ComponentHealth(
            component_id="events_corpus",
            label="Corpus curado de eventos institucionales",
            stage="Etapa 4",
            status="healthy" if n_events > 0 else "missing",
            latest_date=ref_date,
            age_business_days=0,
            age_calendar_days=0,
            detail=f"{n_events} eventos institucionales verificados con fuente y licencia.",
        )
    else:
        events_comp = ComponentHealth(
            component_id="events_corpus",
            label="Corpus curado de eventos institucionales",
            stage="Etapa 4",
            status="missing",
            detail="No se encontró `data/events/curated_events.jsonl`.",
        )

    # Ledgers prospectivos (Etapa 5 y Etapa 7)
    fl_path = root_dir / cfg.forecast_ledger_path
    fl_eval_path = root_dir / cfg.forecast_ledger_eval_path
    fl_entries = load_forecast_ledger(fl_path)
    fl_integrity = verify_forecast_ledger_integrity(fl_entries)
    fl_eval_df = load_forecast_ledger_eval(fl_eval_path)
    fl_matured = (
        int((fl_eval_df["status"] == "madurado_prospectivo").sum())
        if not fl_eval_df.empty and "status" in fl_eval_df.columns
        else 0
    )
    fl_pending = max(0, len(fl_entries) - fl_matured)
    fl_latest = max((e.cutoff_date for e in fl_entries), default=None)
    fl_status: HealthState
    if not fl_entries:
        fl_status = "missing"
    elif not fl_integrity["is_intact"]:
        fl_status = "stale"
    else:
        fl_status, _, _ = _classify_component_age(
            fl_latest,
            ref_date=ref_date,
            warning_bus_days=cfg.warning_age_business_days,
            max_bus_days=cfg.max_forecast_age_business_days,
        )

    ledger_comp = ComponentHealth(
        component_id="forecast_ledger",
        label="Registro prospectivo de pronósticos (SHA-256)",
        stage="Etapa 7",
        status=fl_status,
        latest_date=fl_latest,
        age_business_days=(
            count_business_days_between(fl_latest, ref_date) if fl_latest is not None else None
        ),
        age_calendar_days=max(0, (ref_date - fl_latest).days) if fl_latest is not None else None,
        max_allowed_business_days=cfg.max_forecast_age_business_days,
        detail=(
            f"{len(fl_entries)} emisiones congeladas ({fl_matured} maduradas, "
            f"{fl_pending} pendientes) · integridad SHA-256: "
            f"{'OK' if fl_integrity['is_intact'] else 'ANOMALÍA'}."
        ),
    )

    ext_entries = load_prospective_ledger(root_dir / DEFAULT_PROSPECTIVE_LEDGER_PATH)
    ext_comp = ComponentHealth(
        component_id="extractions_ledger",
        label="Registro prospectivo de extracciones LLM",
        stage="Etapa 5",
        status="healthy" if ext_entries else "missing",
        latest_date=max((e.frozen_cutoff_date for e in ext_entries), default=None),
        detail=f"{len(ext_entries)} extracciones congeladas append-only (SHA-256).",
    )

    # Decisión de frescura específica para pronósticos operativos
    forecast_freshness = evaluate_forecast_freshness(
        forecast_comp.latest_date,
        config=cfg,
        reference_date=ref_date,
    )

    # Historial reciente de ejecuciones
    runs = load_run_history(root_dir / cfg.run_history_path)
    recent = runs[-14:]
    success_rate: float | None = None
    if recent:
        ok_count = sum(1 for r in recent if r.overall_status == "success")
        success_rate = round((ok_count / len(recent)) * 100.0, 1)

    components = [
        bcch_comp,
        tournament_comp,
        forecast_comp,
        events_comp,
        ablation_comp,
        ext_comp,
        scenarios_comp,
        ledger_comp,
    ]

    # Estado global basado en componentes críticos (BCCh + pronósticos + escenarios)
    critical_states = [bcch_comp.status, forecast_comp.status, scenarios_comp.status]
    if "missing" in critical_states:
        overall_status: HealthState = "missing"
    elif "stale" in critical_states or not forecast_freshness.operational_forecasts_enabled:
        overall_status = "stale"
    elif any(c.status in ("warning", "stale") for c in components):
        overall_status = "warning"
    else:
        overall_status = "healthy"

    degradation_reason = (
        None if forecast_freshness.operational_forecasts_enabled else forecast_freshness.reason
    )

    return SystemHealthSnapshot(
        checked_at_utc=now_utc,
        checked_at_santiago=now_local.isoformat(),
        reference_date_santiago=ref_date,
        overall_status=overall_status,
        operational_forecasts_enabled=forecast_freshness.operational_forecasts_enabled,
        degradation_reason=degradation_reason,
        latest_valid_bcch_date=bcch_latest_dt,
        forecast_freshness=forecast_freshness,
        components=components,
        forecast_ledger_total=len(fl_entries),
        forecast_ledger_matured=fl_matured,
        forecast_ledger_pending=fl_pending,
        forecast_ledger_intact=bool(fl_integrity["is_intact"]),
        extractions_ledger_total=len(ext_entries),
        recent_runs_count=len(recent),
        recent_success_rate_pct=success_rate,
    )


def save_health_snapshot(
    snapshot: SystemHealthSnapshot,
    health_path: Path = DEFAULT_HEALTH_STATUS_PATH,
) -> Path:
    """Persiste el snapshot consolidado de salud de forma atómica."""
    health_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = health_path.with_suffix(".json.tmp")
    tmp_path.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(health_path)
    return health_path


def load_health_snapshot(
    health_path: Path = DEFAULT_HEALTH_STATUS_PATH,
) -> SystemHealthSnapshot | None:
    """Carga un snapshot de salud previamente guardado si existe y es válido."""
    if not health_path.exists():
        return None
    try:
        return SystemHealthSnapshot(**json.loads(health_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValidationError, ValueError):
        return None


def components_health_to_dataframe(snapshot: SystemHealthSnapshot) -> pd.DataFrame:
    """Convierte los componentes del snapshot de salud en DataFrame legible."""
    state_labels: dict[HealthState, str] = {
        "healthy": "Vigente",
        "warning": "Aviso de frescura",
        "stale": "Desactualizado (degradado)",
        "missing": "Sin artefacto",
    }
    rows = [
        {
            "Etapa": comp.stage,
            "Componente": comp.label,
            "Estado": state_labels.get(comp.status, comp.status),
            "Última fecha válida": comp.latest_date.isoformat() if comp.latest_date else "n/d",
            "Edad (días hábiles)": (
                f"{comp.age_business_days}" if comp.age_business_days is not None else "n/d"
            ),
            "Límite (días hábiles)": (
                f"{comp.max_allowed_business_days}"
                if comp.max_allowed_business_days is not None
                else "—"
            ),
            "Versión datos": comp.data_version or "—",
            "Detalle": comp.detail,
        }
        for comp in snapshot.components
    ]
    return pd.DataFrame(rows)


__all__ = [
    "ComponentHealth",
    "DEFAULT_FORECAST_LEDGER_EVAL_PATH",
    "DEFAULT_FORECAST_LEDGER_PATH",
    "DEFAULT_HEALTH_STATUS_PATH",
    "DEFAULT_RUN_HISTORY_PATH",
    "ForecastFreshnessDecision",
    "HealthState",
    "SystemHealthSnapshot",
    "collect_system_health",
    "components_health_to_dataframe",
    "count_business_days_between",
    "current_santiago_date",
    "evaluate_forecast_freshness",
    "load_health_snapshot",
    "save_health_snapshot",
]
