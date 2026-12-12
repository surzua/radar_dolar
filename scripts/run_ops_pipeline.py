"""CLI operativo unificado para actualización programada, ledger y salud (Etapa 7)."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from radar_dolar.ingestion import BCChCredentials
from radar_dolar.ops import DEFAULT_OPS_CONFIG_PATH, load_ops_config, run_ops_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta la rutina operativa de Radar de shocks USD/CLP: ingesta BCCh/eventos, "
            "actualización de artefactos, congelamiento/evaluación del forecast ledger "
            "(SHA-256) y actualización de health_status.json + run_history.jsonl."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_OPS_CONFIG_PATH,
        help="Ruta al archivo TOML de configuración operativa (por defecto: configs/ops_v1.toml).",
    )
    parser.add_argument(
        "--trigger",
        type=str,
        default="manual",
        help="Origen de la corrida (ej. manual, github_actions_cron, workflow_dispatch).",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "daily-light"],
        default="full",
        help=(
            "Modo de refresco: 'daily-light' actualiza solo corte vigente y ledgers sin "
            "reescribir Parquets históricos pesados; 'full' ejecuta backtests completos."
        ),
    )
    parser.add_argument(
        "--skip-ingestion",
        action="store_true",
        help="Omite consultas externas a BCCh y feeds RSS (modo offline/auditoría).",
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Omite recálculo de modelos y solo congela/evalúa el ledger y la salud.",
    )
    parser.add_argument(
        "--skip-news-extraction",
        action="store_true",
        help="Omite la extracción incremental diaria de noticias nuevas hacia el ledger LLM.",
    )
    parser.add_argument(
        "--max-daily-llm-events",
        type=int,
        default=10,
        help="Tope máximo de eventos nuevos enviados al LLM por corrida diaria (defecto: 10).",
    )
    parser.add_argument(
        "--llm-request-delay",
        type=float,
        default=4.0,
        help="Pausa en segundos entre llamadas LLM en cron (defecto: 4.0s para cuota gratuita).",
    )
    parser.add_argument(
        "--include-ablation",
        action="store_true",
        help="Incluye actualización completa de Etapa 5 (ablation LLM; desactivado por defecto).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza recálculo completo de artefactos aunque no haya cambios de fecha.",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Finaliza con código de salida 1 si algún paso crítico falla (para CI/alertas).",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    cfg = load_ops_config(args.config)
    creds = BCChCredentials.from_mapping()

    resolved_mode = "daily_light" if args.mode == "daily-light" else "full"
    result = run_ops_pipeline(
        credentials=creds,
        config=cfg,
        root_dir=Path("."),
        trigger=args.trigger,
        mode=resolved_mode,
        skip_ingestion=args.skip_ingestion,
        skip_models=args.skip_models,
        skip_news_extraction=args.skip_news_extraction,
        include_ablation=args.include_ablation,
        force_recompute=args.force,
        max_daily_llm_events=args.max_daily_llm_events,
        llm_request_delay_seconds=args.llm_request_delay,
    )

    rec = result.run_record
    health = result.health_snapshot
    print(f"Run ID: {rec.run_id} | Trigger: {rec.trigger} | Estado: {rec.overall_status}")
    print(f"Inicio Santiago: {rec.started_at_santiago} | Duración: {rec.duration_seconds:.2f}s")
    print(
        f"Último dato BCCh: {health.latest_valid_bcch_date} | "
        f"Salud global: {health.overall_status} | "
        f"Pronósticos operativos activos: {health.operational_forecasts_enabled}"
    )
    print(
        f"Forecast Ledger: nuevas={rec.newly_frozen_forecasts}, "
        f"total={rec.total_ledger_entries}, maduradas={rec.matured_ledger_entries}, "
        f"integridad_sha256={health.forecast_ledger_intact}"
    )
    print("\n=== Detalle de pasos ===")
    for step in rec.steps:
        err = f" | ERROR: {step.error_detail}" if step.error_detail else ""
        print(
            f"- [{step.status.upper():7s}] {step.step:16s} ({step.duration_seconds:5.2f}s): "
            f"{step.message}{err}"
        )

    if args.fail_on_error and rec.overall_status in ("partial", "failed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
