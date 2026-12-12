"""Pipeline reproducible de extracción estructurada, auditoría y Ablation (Etapa 5)."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd

from radar_dolar.config import DEFAULT_CUTOFF_HOUR, DEFAULT_TIMEZONE
from radar_dolar.evaluation import (
    RETROSPECTIVE_KNOWLEDGE_WARNING,
    AblationConfig,
    AblationResult,
    load_ablation_config,
    run_ablation_experiment,
)
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.news import (
    AuditSummary,
    BaseEventExtractor,
    ExtractionBatchResult,
    GeminiAPIExtractor,
    LLMSettings,
    LocalRuleBaselineExtractor,
    OpenAICompatibleLLMExtractor,
    compute_extraction_audit_metrics,
    evaluate_prospective_ledger,
    extractions_to_dataframe,
    freeze_prospective_extractions,
    load_cached_extractions_from_parquet,
    load_events_config,
    load_human_audit_annotations,
    load_manual_extractions,
    load_prompt_template,
    load_prospective_ledger,
    run_extraction_batch,
)
from radar_dolar.pipelines.ingest_bcch import (
    DEFAULT_HISTORY_START_DATE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    HistoryLoadOutcome,
    get_usd_clp_history_with_fallback,
)
from radar_dolar.pipelines.ingest_events import EventsLoadOutcome, get_events_with_fallback

DEFAULT_ABLATION_ARTIFACTS_DIR = Path("artifacts/ablation_v1")

ABLATION_ARTIFACT_FILES: dict[str, str] = {
    "extractions": "extractions.parquet",
    "metrics_overall": "metrics_overall.parquet",
    "ablation_comparison": "ablation_comparison.parquet",
    "shock_metrics": "shock_metrics.parquet",
    "shock_comparison": "shock_comparison.parquet",
    "audit_detail": "audit_detail.parquet",
    "audit_confidence": "audit_confidence.parquet",
    "prospective_eval": "prospective_eval.parquet",
}
ABLATION_MANIFEST_FILE = "manifest.json"
ABLATION_ERRORS_FILE = "extraction_errors.jsonl"


@dataclass(frozen=True)
class AblationArtifacts:
    """Conjunto completo de tablas y manifiesto de Etapa 5."""

    extractions_df: pd.DataFrame
    metrics_overall_df: pd.DataFrame
    ablation_comparison_df: pd.DataFrame
    shock_metrics_df: pd.DataFrame
    shock_comparison_df: pd.DataFrame
    audit_detail_df: pd.DataFrame
    audit_confidence_df: pd.DataFrame
    prospective_eval_df: pd.DataFrame
    manifest: dict[str, Any]


@dataclass(frozen=True)
class AblationLoadOutcome:
    """Resultado explícito de carga o ejecución del experimento de Etapa 5 para UI/CLI."""

    artifacts: AblationArtifacts | None
    mode: Literal["live", "precomputed", "cached_fallback", "unavailable"]
    message: str
    error_detail: str | None = None


def resolve_extractor(
    backend: str = "auto",
    *,
    llm_settings: LLMSettings | None = None,
) -> BaseEventExtractor:
    """Instancia el backend de extracción solicitado o autodetectado por entorno/secretos."""
    key = backend.strip().lower()
    if key == "auto":
        settings = llm_settings or LLMSettings.from_mapping()
        return settings.build_extractor()
    if key in {"local_rule", "baseline", "rule"}:
        return LocalRuleBaselineExtractor()
    if key in {"gemini", "gemini_api"}:
        if llm_settings is not None and llm_settings.gemini_api_key:
            return GeminiAPIExtractor(
                api_key=llm_settings.gemini_api_key,
                model_version=llm_settings.gemini_model,
            )
        return GeminiAPIExtractor.from_env()
    if key in {"openai_compatible", "ollama", "local_llm", "openai"}:
        if llm_settings is not None:
            return OpenAICompatibleLLMExtractor(
                base_url=llm_settings.llm_base_url,
                model_version=llm_settings.llm_model,
                api_key=llm_settings.llm_api_key,
            )
        return OpenAICompatibleLLMExtractor.from_env()
    msg = f"Backend de extractor no reconocido: {backend!r}"
    raise ValueError(msg)


def _build_manifest(
    *,
    cfg: AblationConfig,
    ablation_res: AblationResult,
    batch_res: ExtractionBatchResult,
    audit: AuditSummary,
    prospective_new: int,
    prospective_total: int,
    latest_series_date: str,
    timezone: str,
    generated_at_utc: datetime,
) -> dict[str, Any]:
    now_utc = generated_at_utc.astimezone(UTC)
    now_local = now_utc.astimezone(ZoneInfo(timezone))
    return {
        "schema_version": 1,
        "ablation_id": cfg.ablation_id,
        "data_version": ablation_res.data_version,
        "latest_series_date": latest_series_date,
        "generated_at_utc": now_utc.isoformat(),
        "generated_at_santiago": now_local.isoformat(),
        "timezone": timezone,
        "config": cfg.to_dict(),
        "embargo_counts": {str(k): v for k, v in ablation_res.embargo_counts.items()},
        "retrospective_warning": RETROSPECTIVE_KNOWLEDGE_WARNING,
        "extraction": {
            "backend_name": batch_res.backend_name,
            "model_version": batch_res.model_version,
            "prompt_version": batch_res.prompt_version,
            "prompt_sha256": batch_res.prompt_sha256[:16],
            "total_attempted": batch_res.total_attempted,
            "succeeded": batch_res.succeeded,
            "failed": batch_res.failed,
            "skipped_license": batch_res.skipped_license,
            "extraction_rate_pct": round(batch_res.extraction_rate_pct, 2),
            "total_input_tokens": batch_res.total_input_tokens,
            "total_output_tokens": batch_res.total_output_tokens,
            "total_cost_usd": batch_res.total_cost_usd,
            "avg_latency_ms": batch_res.avg_latency_ms,
        },
        "audit": {
            "n_audited": audit.n_audited,
            "topic_agreement_pct": round(audit.topic_agreement_pct, 2)
            if audit.n_audited > 0
            else None,
            "topic_cohens_kappa": round(audit.topic_cohens_kappa, 3)
            if audit.n_audited > 0
            else None,
            "direction_agreement_pct": round(audit.direction_agreement_pct, 2)
            if audit.n_audited > 0
            else None,
            "direction_cohens_kappa": round(audit.direction_cohens_kappa, 3)
            if audit.n_audited > 0
            else None,
            "date_accuracy_pct": round(audit.date_accuracy_pct, 2) if audit.n_audited > 0 else None,
            "ambiguous_cases_count": audit.ambiguous_cases_count,
        },
        "prospective_ledger": {
            "ledger_path": str(cfg.prospective_ledger_path),
            "newly_frozen_count": prospective_new,
            "total_frozen_entries": prospective_total,
        },
    }


def save_ablation_artifacts(
    artifacts: AblationArtifacts,
    *,
    errors: tuple[Any, ...] = (),
    artifacts_dir: Path = DEFAULT_ABLATION_ARTIFACTS_DIR,
) -> None:
    """Persiste atómicamente las tablas Parquet, manifiesto JSON y log de errores."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {
        "extractions": artifacts.extractions_df,
        "metrics_overall": artifacts.metrics_overall_df,
        "ablation_comparison": artifacts.ablation_comparison_df,
        "shock_metrics": artifacts.shock_metrics_df,
        "shock_comparison": artifacts.shock_comparison_df,
        "audit_detail": artifacts.audit_detail_df,
        "audit_confidence": artifacts.audit_confidence_df,
        "prospective_eval": artifacts.prospective_eval_df,
    }
    for key, filename in ABLATION_ARTIFACT_FILES.items():
        tmp = artifacts_dir / f".{filename}.tmp"
        frames[key].to_parquet(tmp, index=False)
        tmp.replace(artifacts_dir / filename)

    tmp_err = artifacts_dir / f".{ABLATION_ERRORS_FILE}.tmp"
    err_lines = [e.model_dump_json() for e in errors]
    tmp_err.write_text("\n".join(err_lines) + ("\n" if err_lines else ""), encoding="utf-8")
    tmp_err.replace(artifacts_dir / ABLATION_ERRORS_FILE)

    tmp_man = artifacts_dir / f".{ABLATION_MANIFEST_FILE}.tmp"
    tmp_man.write_text(
        json.dumps(artifacts.manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_man.replace(artifacts_dir / ABLATION_MANIFEST_FILE)


def load_ablation_artifacts(
    artifacts_dir: Path = DEFAULT_ABLATION_ARTIFACTS_DIR,
) -> AblationArtifacts | None:
    """Carga los artefactos precalculados de Etapa 5 si existen y son legibles."""
    man_path = artifacts_dir / ABLATION_MANIFEST_FILE
    if not man_path.exists():
        return None
    for filename in ABLATION_ARTIFACT_FILES.values():
        if not (artifacts_dir / filename).exists():
            return None
    try:
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        loaded = {
            key: pd.read_parquet(artifacts_dir / filename)
            for key, filename in ABLATION_ARTIFACT_FILES.items()
        }
    except (OSError, ValueError, json.JSONDecodeError):
        return None

    return AblationArtifacts(
        extractions_df=loaded["extractions"],
        metrics_overall_df=loaded["metrics_overall"],
        ablation_comparison_df=loaded["ablation_comparison"],
        shock_metrics_df=loaded["shock_metrics"],
        shock_comparison_df=loaded["shock_comparison"],
        audit_detail_df=loaded["audit_detail"],
        audit_confidence_df=loaded["audit_confidence"],
        prospective_eval_df=loaded["prospective_eval"],
        manifest=manifest,
    )


def get_ablation_with_fallback(
    credentials: BCChCredentials | None = None,
    *,
    config: AblationConfig | None = None,
    backend: str = "auto",
    llm_settings: LLMSettings | None = None,
    extractor: BaseEventExtractor | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    artifacts_dir: Path = DEFAULT_ABLATION_ARTIFACTS_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
    fetch_live_feeds: bool = True,
    freeze_prospective: bool = True,
    force_recompute: bool = False,
    allow_live_retrain: bool = True,
    history_outcome: HistoryLoadOutcome | None = None,
    events_outcome: EventsLoadOutcome | None = None,
) -> AblationLoadOutcome:
    """Sirve artefactos precalculados vigentes o ejecuta el experimento Ablation de Etapa 5."""
    cfg = config or load_ablation_config()
    cached = load_ablation_artifacts(artifacts_dir=artifacts_dir)

    # En visitas normales de Streamlit (allow_live_retrain=False), servir artefactos precalculados
    # evita reentrenar LightGBM ni consumir cuota LLM de terceros en cada visita.
    if not force_recompute and not allow_live_retrain and cached is not None:
        ext_model = cached.manifest.get("extraction", {}).get("model_version", "n/d")
        cached_date = cached.manifest.get("latest_series_date", "n/d")
        return AblationLoadOutcome(
            artifacts=cached,
            mode="precomputed",
            message=(
                f"Artefactos precalculados servidos al instante (modelo `{ext_model}`, "
                f"corte {cached_date})."
            ),
        )

    resolved_history = history_outcome or get_usd_clp_history_with_fallback(
        credentials=credentials,
        series_id=cfg.series_id,
        start_date=DEFAULT_HISTORY_START_DATE,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        timezone=timezone,
        cutoff_hour=cutoff_hour,
    )

    if resolved_history.df is not None and not resolved_history.df.empty:
        latest_date = pd.to_datetime(resolved_history.df["observation_date"]).dt.date.max()
        latest_date_str = latest_date.isoformat()

        if (
            not force_recompute
            and cached is not None
            and cached.manifest.get("latest_series_date") == latest_date_str
            and cached.manifest.get("config") == cfg.to_dict()
        ):
            mode: Literal["precomputed", "cached_fallback"] = (
                "precomputed" if resolved_history.mode == "live" else "cached_fallback"
            )
            msg = (
                "Resultados precalculados de Etapa 5 servidos sin reentrenar en cada visita."
                if mode == "precomputed"
                else (
                    "Artefactos precalculados alineados con la última serie local "
                    f"(desactualizada): {resolved_history.message}"
                )
            )
            return AblationLoadOutcome(
                artifacts=cached,
                mode=mode,
                message=msg,
                error_detail=resolved_history.error_detail,
            )

        events_cfg = load_events_config()
        resolved_events = events_outcome or get_events_with_fallback(
            config=events_cfg,
            processed_dir=processed_dir,
            fetch_live_feeds=fetch_live_feeds,
        )
        if resolved_events.df is None or resolved_events.df.empty:
            if cached is not None:
                return AblationLoadOutcome(
                    artifacts=cached,
                    mode="cached_fallback",
                    message="Sin eventos disponibles; se muestran artefactos previos.",
                )
            return AblationLoadOutcome(
                artifacts=None,
                mode="unavailable",
                message="No hay corpus de eventos disponible para ejecutar Etapa 5.",
            )

        prompt_text, prompt_sha = load_prompt_template(cfg.prompt_path)
        active_extractor = extractor or resolve_extractor(backend, llm_settings=llm_settings)
        manual_overrides = load_manual_extractions(cfg.manual_extractions_path)
        cached_extractions = load_cached_extractions_from_parquet(
            artifacts_dir / ABLATION_ARTIFACT_FILES["extractions"],
            model_version=active_extractor.model_version,
            prompt_version=cfg.prompt_version,
            prompt_sha256=prompt_sha,
        )

        batch_res = run_extraction_batch(
            resolved_events.df,
            extractor=active_extractor,
            prompt_text=prompt_text,
            prompt_version=cfg.prompt_version,
            prompt_sha256=prompt_sha,
            allowed_third_party_sources=cfg.allowed_third_party_sources,
            manual_overrides=manual_overrides,
            cached_extractions=cached_extractions,
            max_batch_size=cfg.max_llm_batch_size,
            max_cost_usd=cfg.max_llm_cost_usd,
        )
        extractions_df = extractions_to_dataframe(batch_res.records)

        # Unir fecha de disponibilidad exacta del evento para features textuales y ledger
        avail_lookup = resolved_events.df[
            ["event_id", "available_cutoff_date", "title", "source", "category"]
        ].drop_duplicates(subset=["event_id"], keep="last")
        if not extractions_df.empty:
            extractions_df = extractions_df.merge(avail_lookup, on="event_id", how="left")

        annotations = load_human_audit_annotations(cfg.audit_sample_path)
        audit_summary = compute_extraction_audit_metrics(extractions_df, annotations)

        avail_dates_map = {
            str(r.event_id): r.available_cutoff_date
            for r in resolved_events.df[["event_id", "available_cutoff_date"]].itertuples(
                index=False
            )
        }
        prospective_new = 0
        if freeze_prospective and batch_res.records:
            with contextlib.suppress(OSError):
                prospective_new, _ = freeze_prospective_extractions(
                    batch_res.records,
                    cutoff_date=latest_date,
                    available_dates_by_event=avail_dates_map,
                    ledger_path=cfg.prospective_ledger_path,
                )
        ledger_entries = load_prospective_ledger(cfg.prospective_ledger_path)
        prospective_eval_df = evaluate_prospective_ledger(
            ledger_entries,
            resolved_history.df,
            horizon_obs=cfg.shock_horizon_obs,
        )

        data_version = str(resolved_history.metadata.get("version", "local_series"))
        ablation_res = run_ablation_experiment(
            resolved_history.df,
            extractions_df,
            config=cfg,
            data_version=data_version,
        )

        now_utc = datetime.now(UTC)
        manifest = _build_manifest(
            cfg=cfg,
            ablation_res=ablation_res,
            batch_res=batch_res,
            audit=audit_summary,
            prospective_new=prospective_new,
            prospective_total=len(ledger_entries),
            latest_series_date=latest_date_str,
            timezone=timezone,
            generated_at_utc=now_utc,
        )

        artifacts = AblationArtifacts(
            extractions_df=extractions_df,
            metrics_overall_df=ablation_res.metrics_overall_df,
            ablation_comparison_df=ablation_res.ablation_comparison_df,
            shock_metrics_df=ablation_res.shock_metrics_df,
            shock_comparison_df=ablation_res.shock_comparison_df,
            audit_detail_df=audit_summary.audit_detail_df,
            audit_confidence_df=audit_summary.confidence_calibration_df,
            prospective_eval_df=prospective_eval_df,
            manifest=manifest,
        )
        with contextlib.suppress(OSError):
            save_ablation_artifacts(
                artifacts,
                errors=batch_res.errors,
                artifacts_dir=artifacts_dir,
            )

        run_mode: Literal["live", "cached_fallback"] = (
            "live" if resolved_history.mode == "live" else "cached_fallback"
        )
        msg = (
            f"Experimento Ablation ejecutado con extractor `{batch_res.model_version}` "
            f"({batch_res.succeeded} fichas válidas, {batch_res.reused_cached} desde caché, "
            f"tasa {batch_res.extraction_rate_pct:.1f}%)."
        )
        return AblationLoadOutcome(
            artifacts=artifacts,
            mode=run_mode,
            message=msg,
            error_detail=resolved_history.error_detail,
        )

    if cached is not None:
        return AblationLoadOutcome(
            artifacts=cached,
            mode="cached_fallback",
            message=(
                "No se pudo actualizar la serie del BCCh. Se muestran los últimos artefactos "
                "guardados de Etapa 5 (desactualizados)."
            ),
            error_detail=resolved_history.error_detail,
        )

    return AblationLoadOutcome(
        artifacts=None,
        mode="unavailable",
        message="No hay serie histórica ni artefactos previos disponibles para Etapa 5.",
        error_detail=resolved_history.error_detail,
    )
