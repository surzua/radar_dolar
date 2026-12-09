"""CLI reproducible para ingesta y validación del corpus de eventos (Etapa 4)."""

from __future__ import annotations

import argparse
from pathlib import Path

from radar_dolar.news import DEFAULT_EVENTS_CONFIG_PATH, DEFAULT_RAW_EVENTS_DIR, load_events_config
from radar_dolar.pipelines import DEFAULT_PROCESSED_DIR, run_events_ingestion_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ingesta feeds institucionales permitidos, fusiona con el corpus curado, "
            "normaliza disponibilidad horaria y guarda data/processed/events_catalog.parquet."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_EVENTS_CONFIG_PATH,
        help="Ruta al archivo TOML de fuentes permitidas y ventanas.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_EVENTS_DIR,
        help="Directorio para snapshots XML crudos inmutables.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directorio de salida para el catálogo procesado Parquet y metadatos.",
    )
    parser.add_argument(
        "--curated-only",
        action="store_true",
        help="Omite consultas de red a feeds RSS y construye el catálogo solo desde curados.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_events_config(args.config)
    outcome = run_events_ingestion_pipeline(
        config=cfg,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        fetch_live_feeds=not args.curated_only,
    )
    if outcome.df is None:
        raise SystemExit(f"Error: {outcome.message}")

    meta = outcome.metadata
    print(f"Corpus: {meta.get('corpus_id')} | Modo: {outcome.mode}")
    print(
        f"Versión: {meta.get('version')} | Capturado Santiago: {meta.get('captured_at_santiago')}"
    )
    print(
        f"Eventos finales: {meta.get('total_events')} "
        f"(curados: {meta.get('curated_loaded')}, feeds: {meta.get('feed_loaded')}, "
        f"duplicados removidos: {meta.get('duplicates_removed')})"
    )
    print(f"Por categoría: {meta.get('by_category')}")
    print(f"Por precisión horaria: {meta.get('by_precision')}")
    if outcome.error_detail:
        print(f"Advertencias de feeds: {outcome.error_detail}")


if __name__ == "__main__":
    main()
