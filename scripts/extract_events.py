"""CLI para ejecutar extracción estructurada de eventos y congelar ledger prospectivo (Etapa 5)."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from radar_dolar.evaluation import DEFAULT_ABLATION_CONFIG_PATH, load_ablation_config
from radar_dolar.news import (
    LLMSettings,
    compute_extraction_audit_metrics,
    extractions_to_dataframe,
    freeze_prospective_extractions,
    load_events_config,
    load_frozen_event_ids,
    load_human_audit_annotations,
    load_manual_extractions,
    load_prompt_template,
    run_extraction_batch,
)
from radar_dolar.pipelines import get_events_with_fallback, resolve_extractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extrae fichas estructuradas del corpus de eventos y congela el ledger prospectivo."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_ABLATION_CONFIG_PATH,
        help="Configuración TOML de Etapa 5.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "local_rule", "gemini", "openai_compatible"],
        default="auto",
        help=(
            "Backend extractor a utilizar ('auto' detecta GEMINI_API_KEY / LLM_BASE_URL "
            "y cae a baseline local sin costo)."
        ),
    )
    parser.add_argument(
        "--curated-only",
        action="store_true",
        help="Evita llamadas de red a RSS y usa solo el corpus curado.",
    )
    parser.add_argument(
        "--freeze-prospective",
        action="store_true",
        help="Congela las nuevas extracciones en el ledger prospectivo append-only.",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Omite event_id ya congelados en el ledger para ese modelo y prompt (ahorra cuota).",
    )
    parser.add_argument(
        "--max-new-events",
        type=int,
        default=None,
        help="Tope máximo de llamadas nuevas a API externa en esta ejecución.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=None,
        help="Pausa en segundos entre llamadas a Gemini (útil para cuota gratuita, ej. 4.0).",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    cfg = load_ablation_config(args.config)
    events_cfg = load_events_config()
    events_outcome = get_events_with_fallback(
        config=events_cfg,
        fetch_live_feeds=not args.curated_only,
    )
    if events_outcome.df is None or events_outcome.df.empty:
        raise SystemExit(f"Error: {events_outcome.message}")

    prompt_text, prompt_sha = load_prompt_template(cfg.prompt_path)
    llm_settings = LLMSettings.from_mapping()
    if args.backend == "auto" and args.request_delay is not None:
        extractor = llm_settings.build_extractor(request_delay_seconds=args.request_delay)
    else:
        extractor = resolve_extractor(args.backend, llm_settings=llm_settings)
        if args.request_delay is not None and hasattr(extractor, "request_delay_seconds"):
            extractor.request_delay_seconds = max(0.0, float(args.request_delay))
    manual_overrides = load_manual_extractions(cfg.manual_extractions_path)

    skip_ids: set[str] = set()
    if args.incremental:
        skip_ids = load_frozen_event_ids(
            cfg.prospective_ledger_path,
            model_version=extractor.model_version,
            prompt_version=cfg.prompt_version,
            prompt_sha256=prompt_sha,
        )

    batch = run_extraction_batch(
        events_outcome.df,
        extractor=extractor,
        prompt_text=prompt_text,
        prompt_version=cfg.prompt_version,
        prompt_sha256=prompt_sha,
        allowed_third_party_sources=cfg.allowed_third_party_sources,
        manual_overrides=manual_overrides,
        skip_event_ids=skip_ids,
        max_batch_size=(
            args.max_new_events if args.max_new_events is not None else cfg.max_llm_batch_size
        ),
        max_cost_usd=cfg.max_llm_cost_usd,
    )

    df = extractions_to_dataframe(batch.records)
    print(f"Extractor: {batch.backend_name} ({batch.model_version})")
    print(f"Prompt: {batch.prompt_version} (sha256={batch.prompt_sha256[:12]})")
    print(
        f"Resultado: {batch.succeeded}/{batch.total_attempted} válidas "
        f"({batch.extraction_rate_pct:.1f}%), fallos={batch.failed}, "
        f"bloqueadas por licencia={batch.skipped_license}, coste=${batch.total_cost_usd:.4f} USD"
    )

    annotations = load_human_audit_annotations(cfg.audit_sample_path)
    audit = compute_extraction_audit_metrics(df, annotations)
    if audit.n_audited > 0:
        print(
            f"Auditoría humana (n={audit.n_audited}): "
            f"tema={audit.topic_agreement_pct:.1f}% (κ={audit.topic_cohens_kappa:.3f}), "
            f"dirección={audit.direction_agreement_pct:.1f}% "
            f"(κ={audit.direction_cohens_kappa:.3f}), "
            f"fechas={audit.date_accuracy_pct:.1f}%"
        )

    if args.freeze_prospective and batch.records:
        avail_map = {
            str(r.event_id): r.available_cutoff_date
            for r in events_outcome.df[["event_id", "available_cutoff_date"]].itertuples(
                index=False
            )
        }
        newly, total = freeze_prospective_extractions(
            batch.records,
            cutoff_date=date.today(),
            available_dates_by_event=avail_map,
            ledger_path=cfg.prospective_ledger_path,
        )
        print(f"Ledger prospectivo: +{newly} congeladas (total={total})")


if __name__ == "__main__":
    main()
