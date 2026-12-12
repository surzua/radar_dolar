"""Orquestador operativo unificado para actualización programada y auditoría (Etapa 7)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd

from radar_dolar.evaluation import (
    load_ablation_config,
    load_forecast_config,
    load_scenarios_config,
    load_tournament_config,
)
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.news import (
    LLMSettings,
    freeze_prospective_extractions,
    load_frozen_event_ids,
    load_manual_extractions,
    load_prompt_template,
    run_extraction_batch,
)
from radar_dolar.ops.config import OpsConfig, load_ops_config
from radar_dolar.ops.forecast_ledger import (
    evaluate_forecast_ledger,
    freeze_latest_forecasts,
    load_forecast_ledger,
    save_forecast_ledger_eval,
)
from radar_dolar.ops.health import (
    SystemHealthSnapshot,
    collect_system_health,
    save_health_snapshot,
)
from radar_dolar.ops.run_log import (
    PipelineRunRecord,
    RunOverallStatus,
    StepOutcomeRecord,
    append_run_record,
    default_community_impact_state,
    save_community_impact,
)
from radar_dolar.pipelines import (
    DEFAULT_ABLATION_ARTIFACTS_DIR,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_FORECAST_ARTIFACTS_DIR,
    DEFAULT_HISTORY_START_DATE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_SCENARIOS_ARTIFACTS_DIR,
    EventsLoadOutcome,
    HistoryLoadOutcome,
    get_ablation_with_fallback,
    get_forecasts_with_fallback,
    get_scenarios_with_fallback,
    get_tournament_with_fallback,
    load_forecast_artifacts,
    load_processed_history,
    refresh_latest_forecasts_lightweight,
    resolve_extractor,
    run_bcch_history_pipeline,
    run_events_ingestion_pipeline,
)

OpsRefreshMode = Literal["full", "daily_light"]


@dataclass(frozen=True)
class OpsPipelineResult:
    """Resultado consolidado de una ejecución del pipeline operativo."""

    run_record: PipelineRunRecord
    health_snapshot: SystemHealthSnapshot
    ledger_eval_df: pd.DataFrame


def _load_best_series_for_ledger(root_dir: Path) -> pd.DataFrame:
    """Obtiene la serie BCCh disponible localmente o reconstruida desde artefactos."""
    processed = load_processed_history(root_dir / DEFAULT_PROCESSED_DIR)
    if processed is not None:
        df, _ = processed
        return df[["observation_date", "value"]].copy()

    # Fallback determinista offline: reconstruir la serie observada a partir de
    # reference_price_clp y actual_price_clp ya presentes en forecast_v1 o tournament_v1.
    for rel_path in (
        Path("artifacts/forecast_v1/predictions.parquet"),
        Path("artifacts/tournament_v1/predictions.parquet"),
    ):
        cand = root_dir / rel_path
        if not cand.exists():
            continue
        try:
            preds = pd.read_parquet(cand)
            frames: list[pd.DataFrame] = []
            if {"cutoff_date", "reference_price_clp"}.issubset(preds.columns):
                ref_part = preds[["cutoff_date", "reference_price_clp"]].rename(
                    columns={"cutoff_date": "observation_date", "reference_price_clp": "value"}
                )
                frames.append(ref_part)
            if {"target_date", "actual_price_clp"}.issubset(preds.columns):
                act_part = (
                    preds[["target_date", "actual_price_clp"]]
                    .dropna(subset=["target_date", "actual_price_clp"])
                    .rename(
                        columns={"target_date": "observation_date", "actual_price_clp": "value"}
                    )
                )
                frames.append(act_part)
            if frames:
                merged = pd.concat(frames, ignore_index=True)
                merged["observation_date"] = pd.to_datetime(merged["observation_date"]).dt.date
                merged["value"] = pd.to_numeric(merged["value"], errors="coerce")
                merged = (
                    merged.dropna(subset=["observation_date", "value"])
                    .drop_duplicates(subset=["observation_date"], keep="last")
                    .sort_values("observation_date")
                    .reset_index(drop=True)
                )
                if not merged.empty:
                    return merged
        except (OSError, ValueError):
            continue

    return pd.DataFrame(columns=["observation_date", "value"])


def run_ops_pipeline(
    *,
    credentials: BCChCredentials | None = None,
    config: OpsConfig | None = None,
    root_dir: Path = Path("."),
    trigger: str = "manual",
    mode: OpsRefreshMode = "full",
    skip_ingestion: bool = False,
    skip_models: bool = False,
    skip_news_extraction: bool = False,
    include_ablation: bool = False,
    force_recompute: bool = False,
    max_daily_llm_events: int = 10,
    llm_request_delay_seconds: float = 4.0,
    llm_backend: str = "auto",
    reference_date: date | None = None,
) -> OpsPipelineResult:
    """Ejecuta de forma resiliente el flujo operativo de Etapa 7.

    Principios garantizados:
    - Si falla un paso (ej. API BCCh caída), nunca sobrescribe artefactos válidos previos.
    - Reutiliza la serie BCCh y eventos ya ingeridos (1 consulta a ``F073.TCO.PRE.Z.D``).
    - Soporta ``mode="daily_light"`` (refresco diario liviano de corte vigente + ledgers sin
      reescribir Parquets históricos pesados) y ``mode="full"`` (backtest completo semanal).
    - Extrae y congela incrementalmente solo eventos RSS nuevos en ``frozen_extractions.jsonl``
      sin consumir cuota LLM en eventos ya procesados y sin romper el flujo ante ``429``.
    - Congela pronósticos nuevos de forma estrictamente *append-only* con SHA-256.
    - Evalúa pronósticos madurados y actualiza ``health_status.json`` + ``run_history.jsonl``.
    """
    cfg = config or load_ops_config(root_dir / "configs" / "ops_v1.toml")
    creds = credentials or BCChCredentials.from_mapping()
    started_utc = datetime.now(UTC)
    started_local = started_utc.astimezone(ZoneInfo(cfg.timezone))
    run_id = f"ops_{started_utc.strftime('%Y%m%dT%H%M%SZ')}"
    t_all = time.perf_counter()

    steps: list[StepOutcomeRecord] = []
    data_version: str | None = None
    latest_bcch_date: date | None = None
    prefetched_history: HistoryLoadOutcome | None = None
    prefetched_events: EventsLoadOutcome | None = None

    raw_dir = root_dir / DEFAULT_RAW_DIR
    processed_dir = root_dir / DEFAULT_PROCESSED_DIR

    # 1. Ingesta BCCh
    t0 = time.perf_counter()
    if skip_ingestion:
        steps.append(
            StepOutcomeRecord(
                step="ingest_bcch",
                status="skipped",
                duration_seconds=time.perf_counter() - t0,
                message="Ingesta BCCh omitida por bandera --skip-ingestion.",
            )
        )
    elif not creds.is_configured:
        steps.append(
            StepOutcomeRecord(
                step="ingest_bcch",
                status="skipped",
                duration_seconds=time.perf_counter() - t0,
                message=(
                    "Credenciales BCCh no configuradas; se preservan datos y artefactos previos."
                ),
            )
        )
    else:
        try:
            df_bcch, meta_bcch, report = run_bcch_history_pipeline(
                credentials=creds,
                start_date=DEFAULT_HISTORY_START_DATE,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                timezone=cfg.timezone,
                cutoff_hour=cfg.cutoff_hour,
            )
            data_version = str(meta_bcch.get("version"))
            latest_bcch_date = date.fromisoformat(str(meta_bcch["max_date"])[:10])
            prefetched_history = HistoryLoadOutcome(
                df=df_bcch,
                metadata=meta_bcch,
                mode="live",
                message="Serie histórica actualizada y validada desde la API del BCCh.",
            )
            steps.append(
                StepOutcomeRecord(
                    step="ingest_bcch",
                    status="ok",
                    duration_seconds=time.perf_counter() - t0,
                    message=(
                        f"{len(df_bcch)} observaciones válidas hasta {latest_bcch_date.isoformat()}"
                        f" (cuarentena={report.quarantined_rows})."
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001
            steps.append(
                StepOutcomeRecord(
                    step="ingest_bcch",
                    status="error",
                    duration_seconds=time.perf_counter() - t0,
                    message="Falló ingesta BCCh; se preservan los últimos datos válidos.",
                    error_detail=str(exc),
                )
            )

    # 2. Ingesta de eventos RSS + curados
    t0 = time.perf_counter()
    if skip_ingestion:
        steps.append(
            StepOutcomeRecord(
                step="ingest_events",
                status="skipped",
                duration_seconds=time.perf_counter() - t0,
                message="Ingesta de eventos omitida por bandera --skip-ingestion.",
            )
        )
    else:
        try:
            ev_out = run_events_ingestion_pipeline(
                processed_dir=processed_dir,
                fetch_live_feeds=True,
            )
            prefetched_events = ev_out
            n_ev = len(ev_out.df) if ev_out.df is not None else 0
            steps.append(
                StepOutcomeRecord(
                    step="ingest_events",
                    status="ok" if ev_out.df is not None else "error",
                    duration_seconds=time.perf_counter() - t0,
                    message=f"Modo={ev_out.mode} · {n_ev} eventos ({ev_out.message})",
                    error_detail=ev_out.error_detail,
                )
            )
        except Exception as exc:  # noqa: BLE001
            steps.append(
                StepOutcomeRecord(
                    step="ingest_events",
                    status="error",
                    duration_seconds=time.perf_counter() - t0,
                    message="Falló actualización de eventos; se mantiene corpus previo.",
                    error_detail=str(exc),
                )
            )

    # 2b. Extracción incremental diaria de noticias nuevas hacia el ledger prospectivo (Etapa 5)
    t0 = time.perf_counter()
    if skip_ingestion or skip_news_extraction:
        reason = (
            "omitida por bandera --skip-ingestion."
            if skip_ingestion
            else "omitida por bandera --skip-news-extraction."
        )
        steps.append(
            StepOutcomeRecord(
                step="freeze_news_extractions",
                status="skipped",
                duration_seconds=time.perf_counter() - t0,
                message=f"Extracción incremental de noticias {reason}",
            )
        )
    elif prefetched_events is None or prefetched_events.df is None or prefetched_events.df.empty:
        steps.append(
            StepOutcomeRecord(
                step="freeze_news_extractions",
                status="skipped",
                duration_seconds=time.perf_counter() - t0,
                message="Sin eventos disponibles para extracción incremental.",
            )
        )
    else:
        try:
            llm_settings = LLMSettings.from_mapping()
            if llm_backend == "auto" and llm_settings.backend == "local_rule":
                steps.append(
                    StepOutcomeRecord(
                        step="freeze_news_extractions",
                        status="skipped",
                        duration_seconds=time.perf_counter() - t0,
                        message=(
                            "Sin API key LLM configurada; extracción incremental omitida para "
                            "no mezclar backends en el ledger prospectivo."
                        ),
                    )
                )
            else:
                a_cfg = load_ablation_config(root_dir / "configs" / "ablation_v1.toml")
                prompt_path = root_dir / a_cfg.prompt_path
                prompt_text, prompt_sha = load_prompt_template(prompt_path)
                if llm_backend == "auto":
                    active_ext = llm_settings.build_extractor(
                        request_delay_seconds=llm_request_delay_seconds,
                    )
                else:
                    active_ext = resolve_extractor(llm_backend, llm_settings=llm_settings)
                    if hasattr(active_ext, "request_delay_seconds"):
                        active_ext.request_delay_seconds = max(
                            0.0, float(llm_request_delay_seconds)
                        )

                ext_ledger_path = root_dir / a_cfg.prospective_ledger_path
                frozen_ids = load_frozen_event_ids(
                    ext_ledger_path,
                    model_version=active_ext.model_version,
                    prompt_version=a_cfg.prompt_version,
                    prompt_sha256=prompt_sha,
                )
                events_df = prefetched_events.df
                allowed_set = set(a_cfg.allowed_third_party_sources)
                pending_mask = ~events_df["event_id"].astype(str).isin(frozen_ids)
                if active_ext.sends_to_third_party and "source_id" in events_df.columns:
                    pending_mask = pending_mask & events_df["source_id"].astype(str).isin(
                        allowed_set
                    )
                pending_df = events_df.loc[pending_mask].copy()

                if pending_df.empty:
                    steps.append(
                        StepOutcomeRecord(
                            step="freeze_news_extractions",
                            status="ok",
                            duration_seconds=time.perf_counter() - t0,
                            message=(
                                f"Extractor `{active_ext.model_version}`: 0 eventos nuevos por "
                                "extraer (ledger prospectivo al día; 0 llamadas API)."
                            ),
                        )
                    )
                else:
                    manual_overrides = load_manual_extractions(
                        root_dir / a_cfg.manual_extractions_path
                    )
                    batch = run_extraction_batch(
                        pending_df,
                        extractor=active_ext,
                        prompt_text=prompt_text,
                        prompt_version=a_cfg.prompt_version,
                        prompt_sha256=prompt_sha,
                        allowed_third_party_sources=a_cfg.allowed_third_party_sources,
                        manual_overrides=manual_overrides,
                        skip_event_ids=frozen_ids,
                        max_batch_size=max(1, int(max_daily_llm_events)),
                        max_cost_usd=a_cfg.max_llm_cost_usd,
                    )
                    newly_frozen_ext = 0
                    total_frozen_ext = len(frozen_ids)
                    if batch.records:
                        avail_map = (
                            {
                                str(r.event_id): r.available_cutoff_date
                                for r in pending_df[
                                    ["event_id", "available_cutoff_date"]
                                ].itertuples(index=False)
                            }
                            if "available_cutoff_date" in pending_df.columns
                            else None
                        )
                        newly_frozen_ext, total_frozen_ext = freeze_prospective_extractions(
                            batch.records,
                            cutoff_date=latest_bcch_date or reference_date or started_local.date(),
                            available_dates_by_event=avail_map,
                            ledger_path=ext_ledger_path,
                        )
                    api_err_detail = (
                        "; ".join(
                            f"{e.event_id}: {e.error_type}"
                            for e in batch.errors
                            if e.error_type != "license_blocked"
                        )[:240]
                        or None
                    )
                    # Aislamiento de fallos LLM: un 429/timeout de cuota gratuita no debe
                    # bloquear la publicación diaria de pronósticos BCCh; los eventos fallidos
                    # se reintentarán automáticamente el siguiente día hábil.
                    steps.append(
                        StepOutcomeRecord(
                            step="freeze_news_extractions",
                            status="ok",
                            duration_seconds=time.perf_counter() - t0,
                            message=(
                                f"Extractor `{active_ext.model_version}`: +{newly_frozen_ext} "
                                f"congeladas (pendientes={len(pending_df)}, "
                                f"fallos_no_fatales={batch.failed}, "
                                f"tokens={batch.total_input_tokens}+{batch.total_output_tokens}, "
                                f"total_ledger={total_frozen_ext})."
                            ),
                            error_detail=api_err_detail,
                        )
                    )
        except Exception as exc:  # noqa: BLE001
            steps.append(
                StepOutcomeRecord(
                    step="freeze_news_extractions",
                    status="ok",
                    duration_seconds=time.perf_counter() - t0,
                    message=(
                        "Extracción incremental LLM diferida por error no fatal; "
                        "el pipeline BCCh continúa."
                    ),
                    error_detail=str(exc),
                )
            )

    # 3. Modelos y artefactos (Torneo, Pronósticos, Escenarios y Ablation opcional)
    if skip_models:
        for step_name in ("run_tournament", "run_forecasts", "run_scenarios"):
            steps.append(
                StepOutcomeRecord(
                    step=step_name,
                    status="skipped",
                    duration_seconds=0.0,
                    message=f"{step_name} omitido por bandera --skip-models.",
                )
            )
    else:
        # 3a. Torneo (Etapa 2)
        t0 = time.perf_counter()
        if mode == "daily_light" and not force_recompute:
            steps.append(
                StepOutcomeRecord(
                    step="run_tournament",
                    status="skipped",
                    duration_seconds=time.perf_counter() - t0,
                    message=(
                        "Torneo omitido en modo daily_light (backtest completo semanal en viernes)."
                    ),
                )
            )
        else:
            try:
                t_cfg = load_tournament_config(root_dir / "configs" / "tournament_v1.toml")
                t_kwargs: dict[str, object] = {
                    "credentials": creds,
                    "config": t_cfg,
                    "raw_dir": raw_dir,
                    "processed_dir": processed_dir,
                    "artifacts_dir": root_dir / DEFAULT_ARTIFACTS_DIR,
                    "timezone": cfg.timezone,
                    "cutoff_hour": cfg.cutoff_hour,
                }
                if force_recompute:
                    t_kwargs["force_recompute"] = True
                if prefetched_history is not None:
                    t_kwargs["history_outcome"] = prefetched_history
                t_out = get_tournament_with_fallback(**t_kwargs)  # type: ignore[arg-type]
                steps.append(
                    StepOutcomeRecord(
                        step="run_tournament",
                        status="ok" if t_out.predictions_df is not None else "error",
                        duration_seconds=time.perf_counter() - t0,
                        message=f"Modo={t_out.mode} · {t_out.message}",
                        error_detail=t_out.error_detail,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                steps.append(
                    StepOutcomeRecord(
                        step="run_tournament",
                        status="error",
                        duration_seconds=time.perf_counter() - t0,
                        message="Error al actualizar torneo; artefactos previos preservados.",
                        error_detail=str(exc),
                    )
                )

        # 3b. Pronósticos probabilísticos (Etapa 3)
        t0 = time.perf_counter()
        try:
            f_cfg = load_forecast_config(root_dir / "configs" / "forecast_v1.toml")
            if mode == "daily_light" and not force_recompute:
                f_light_kwargs: dict[str, object] = {
                    "credentials": creds,
                    "config": f_cfg,
                    "raw_dir": raw_dir,
                    "processed_dir": processed_dir,
                    "artifacts_dir": root_dir / DEFAULT_FORECAST_ARTIFACTS_DIR,
                    "timezone": cfg.timezone,
                    "cutoff_hour": cfg.cutoff_hour,
                    "force_recompute": False,
                }
                if prefetched_history is not None:
                    f_light_kwargs["history_outcome"] = prefetched_history
                f_out = refresh_latest_forecasts_lightweight(**f_light_kwargs)  # type: ignore[arg-type]
            else:
                f_kwargs: dict[str, object] = {
                    "credentials": creds,
                    "config": f_cfg,
                    "raw_dir": raw_dir,
                    "processed_dir": processed_dir,
                    "artifacts_dir": root_dir / DEFAULT_FORECAST_ARTIFACTS_DIR,
                    "timezone": cfg.timezone,
                    "cutoff_hour": cfg.cutoff_hour,
                    "force_recompute": force_recompute,
                    "allow_live_retrain": creds.is_configured or force_recompute,
                }
                if prefetched_history is not None:
                    f_kwargs["history_outcome"] = prefetched_history
                f_out = get_forecasts_with_fallback(**f_kwargs)  # type: ignore[arg-type]
            steps.append(
                StepOutcomeRecord(
                    step="run_forecasts",
                    status="ok" if f_out.artifacts is not None else "error",
                    duration_seconds=time.perf_counter() - t0,
                    message=f"Modo={f_out.mode} · {f_out.message}",
                    error_detail=f_out.error_detail,
                )
            )
        except Exception as exc:  # noqa: BLE001
            steps.append(
                StepOutcomeRecord(
                    step="run_forecasts",
                    status="error",
                    duration_seconds=time.perf_counter() - t0,
                    message="Error al actualizar pronósticos; artefactos previos preservados.",
                    error_detail=str(exc),
                )
            )

        # 3c. Laboratorio de escenarios (Etapa 6)
        t0 = time.perf_counter()
        if mode == "daily_light" and not force_recompute:
            steps.append(
                StepOutcomeRecord(
                    step="run_scenarios",
                    status="skipped",
                    duration_seconds=time.perf_counter() - t0,
                    message=(
                        "Escenarios omitido en modo daily_light "
                        "(reajuste semanal completo en viernes)."
                    ),
                )
            )
        else:
            try:
                s_cfg = load_scenarios_config(root_dir / "configs" / "scenarios_v1.toml")
                s_kwargs: dict[str, object] = {
                    "credentials": creds,
                    "config": s_cfg,
                    "raw_dir": raw_dir,
                    "processed_dir": processed_dir,
                    "artifacts_dir": root_dir / DEFAULT_SCENARIOS_ARTIFACTS_DIR,
                    "timezone": cfg.timezone,
                    "cutoff_hour": cfg.cutoff_hour,
                    "force_recompute": force_recompute,
                    "allow_live_retrain": creds.is_configured or force_recompute,
                }
                if prefetched_history is not None:
                    s_kwargs["history_outcome"] = prefetched_history
                s_out = get_scenarios_with_fallback(**s_kwargs)  # type: ignore[arg-type]
                steps.append(
                    StepOutcomeRecord(
                        step="run_scenarios",
                        status="ok" if s_out.artifacts is not None else "error",
                        duration_seconds=time.perf_counter() - t0,
                        message=f"Modo={s_out.mode} · {s_out.message}",
                        error_detail=s_out.error_detail,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                steps.append(
                    StepOutcomeRecord(
                        step="run_scenarios",
                        status="error",
                        duration_seconds=time.perf_counter() - t0,
                        message="Error al actualizar escenarios; artefactos previos preservados.",
                        error_detail=str(exc),
                    )
                )

    # 3d. Ablation LLM (solo bajo demanda explícita para no consumir cuota en cron)
    t0 = time.perf_counter()
    if include_ablation:
        try:
            a_cfg = load_ablation_config(root_dir / "configs" / "ablation_v1.toml")
            a_kwargs: dict[str, object] = {
                "credentials": creds,
                "config": a_cfg,
                "raw_dir": raw_dir,
                "processed_dir": processed_dir,
                "artifacts_dir": root_dir / DEFAULT_ABLATION_ARTIFACTS_DIR,
                "timezone": cfg.timezone,
                "cutoff_hour": cfg.cutoff_hour,
                "force_recompute": force_recompute,
                "allow_live_retrain": True,
            }
            if prefetched_history is not None:
                a_kwargs["history_outcome"] = prefetched_history
            if prefetched_events is not None:
                a_kwargs["events_outcome"] = prefetched_events
            a_out = get_ablation_with_fallback(**a_kwargs)  # type: ignore[arg-type]
            steps.append(
                StepOutcomeRecord(
                    step="run_ablation",
                    status="ok" if a_out.artifacts is not None else "error",
                    duration_seconds=time.perf_counter() - t0,
                    message=f"Modo={a_out.mode} · {a_out.message}",
                    error_detail=a_out.error_detail,
                )
            )
        except Exception as exc:  # noqa: BLE001
            steps.append(
                StepOutcomeRecord(
                    step="run_ablation",
                    status="error",
                    duration_seconds=time.perf_counter() - t0,
                    message="Error en ablation LLM; artefactos previos preservados.",
                    error_detail=str(exc),
                )
            )
    else:
        steps.append(
            StepOutcomeRecord(
                step="run_ablation",
                status="skipped",
                duration_seconds=time.perf_counter() - t0,
                message=(
                    "Ablation LLM omitido en rutina automática (ejecutar con --include-ablation)."
                ),
            )
        )

    # 4. Congelar y evaluar registro prospectivo de pronósticos (Forecast Ledger)
    t0 = time.perf_counter()
    newly_frozen = 0
    total_ledger = 0
    matured_ledger = 0
    ledger_eval_df = pd.DataFrame()
    ledger_path = root_dir / cfg.forecast_ledger_path
    ledger_eval_path = root_dir / cfg.forecast_ledger_eval_path
    try:
        forecast_art = load_forecast_artifacts(root_dir / DEFAULT_FORECAST_ARTIFACTS_DIR)
        if forecast_art is not None and not forecast_art.latest_forecasts_df.empty:
            newly_frozen, total_ledger = freeze_latest_forecasts(
                forecast_art.latest_forecasts_df,
                ledger_path=ledger_path,
                frozen_at_utc=datetime.now(UTC),
            )
            if data_version is None and forecast_art.manifest.get("data_version"):
                data_version = str(forecast_art.manifest["data_version"])
        entries = load_forecast_ledger(ledger_path)
        total_ledger = len(entries)
        series_df = _load_best_series_for_ledger(root_dir)
        if latest_bcch_date is None and not series_df.empty:
            latest_bcch_date = max(series_df["observation_date"])
        ledger_eval_df = evaluate_forecast_ledger(entries, series_df)
        save_forecast_ledger_eval(ledger_eval_df, ledger_eval_path)
        if not ledger_eval_df.empty:
            matured_ledger = int((ledger_eval_df["status"] == "madurado_prospectivo").sum())
        steps.append(
            StepOutcomeRecord(
                step="forecast_ledger",
                status="ok",
                duration_seconds=time.perf_counter() - t0,
                message=(
                    f"Nuevas emisiones congeladas={newly_frozen}, total={total_ledger}, "
                    f"maduradas={matured_ledger}."
                ),
            )
        )
    except Exception as exc:  # noqa: BLE001
        steps.append(
            StepOutcomeRecord(
                step="forecast_ledger",
                status="error",
                duration_seconds=time.perf_counter() - t0,
                message="Error al congelar/evaluar el forecast ledger.",
                error_detail=str(exc),
            )
        )

    # 5. Asegurar archivos base de gobernanza (correcciones e impacto)
    corrections_path = root_dir / cfg.data_corrections_path
    if not corrections_path.exists():
        corrections_path.parent.mkdir(parents=True, exist_ok=True)
        corrections_path.write_text("", encoding="utf-8")

    impact_path = root_dir / cfg.community_impact_path
    if not impact_path.exists():
        save_community_impact(
            default_community_impact_state(today=reference_date or started_local.date()),
            impact_path,
        )

    # 6. Determinar estado global de la corrida y registrar en run_history.jsonl
    error_count = sum(1 for s in steps if s.status == "error")
    ok_count = sum(1 for s in steps if s.status == "ok")
    if error_count == 0 and ok_count > 0:
        overall: RunOverallStatus = "success"
    elif error_count == 0 and ok_count == 0:
        overall = "skipped"
    elif ok_count > 0:
        overall = "partial"
    else:
        overall = "failed"

    finished_utc = datetime.now(UTC)
    run_record = PipelineRunRecord(
        run_id=run_id,
        started_at_utc=started_utc,
        finished_at_utc=finished_utc,
        started_at_santiago=started_local.isoformat(timespec="seconds"),
        trigger=trigger,
        overall_status=overall,
        duration_seconds=round(time.perf_counter() - t_all, 3),
        data_version=data_version,
        latest_bcch_date=latest_bcch_date,
        newly_frozen_forecasts=newly_frozen,
        total_ledger_entries=total_ledger,
        matured_ledger_entries=matured_ledger,
        steps=steps,
    )
    append_run_record(run_record, root_dir / cfg.run_history_path)

    # 7. Construir y guardar snapshot consolidado de salud
    health_snapshot = collect_system_health(
        root_dir=root_dir,
        config=cfg,
        reference_date=reference_date,
        checked_at_utc=finished_utc,
    )
    save_health_snapshot(health_snapshot, root_dir / cfg.health_status_path)

    return OpsPipelineResult(
        run_record=run_record,
        health_snapshot=health_snapshot,
        ledger_eval_df=ledger_eval_df,
    )
