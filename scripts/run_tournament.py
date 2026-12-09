"""CLI reproducible para ejecutar el Torneo de benchmarks (Etapa 2)."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from radar_dolar.evaluation import load_tournament_config
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.pipelines import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    get_tournament_with_fallback,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta el torneo retrospectivo de benchmarks USD/CLP y guarda artefactos."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tournament_v1.toml"),
        help="Ruta al archivo TOML de configuración congelada del torneo.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directorio de salida para artefactos Parquet/JSON.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    cfg = load_tournament_config(args.config)
    creds = BCChCredentials.from_mapping()

    outcome = get_tournament_with_fallback(
        credentials=creds,
        config=cfg,
        raw_dir=DEFAULT_RAW_DIR,
        processed_dir=DEFAULT_PROCESSED_DIR,
        artifacts_dir=args.artifacts_dir,
    )
    if outcome.metrics_overall_df is None:
        raise SystemExit(f"Error: {outcome.message}")

    print(f"Torneo: {cfg.tournament_id} | Modo: {outcome.mode}")
    print(f"Versión de datos: {outcome.manifest.get('data_version')}")
    print(f"Embargo por horizonte (obs.): {outcome.manifest.get('embargo_counts')}")
    print("\nResumen de métricas:")
    cols = [
        "split",
        "horizon_obs",
        "model_id",
        "n_obs",
        "mae_clp",
        "median_ae_clp",
        "mean_pinball_loss",
        "coverage_80_pct",
        "avg_width_clp",
    ]
    print(outcome.metrics_overall_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
