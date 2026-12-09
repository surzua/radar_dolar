"""CLI reproducible para ejecutar el pipeline de Etapa 3 (pronósticos probabilísticos y alertas)."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from radar_dolar.evaluation import load_forecast_config
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.pipelines import (
    DEFAULT_FORECAST_ARTIFACTS_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    get_forecasts_with_fallback,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta el backtest walk-forward probabilístico (LightGBM cuantílico, GARCH-t, "
            "benchmarks y clasificador de shocks) y guarda artefactos versionados."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/forecast_v1.toml"),
        help="Ruta al archivo TOML de configuración congelada de Etapa 3.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_FORECAST_ARTIFACTS_DIR,
        help="Directorio de salida para artefactos Parquet/JSON.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza recálculo aunque existan artefactos vigentes para la misma fecha.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    cfg = load_forecast_config(args.config)
    creds = BCChCredentials.from_mapping()

    outcome = get_forecasts_with_fallback(
        credentials=creds,
        config=cfg,
        raw_dir=DEFAULT_RAW_DIR,
        processed_dir=DEFAULT_PROCESSED_DIR,
        artifacts_dir=args.artifacts_dir,
        force_recompute=args.force,
    )
    if outcome.artifacts is None:
        raise SystemExit(f"Error: {outcome.message}")

    art = outcome.artifacts
    manifest = art.manifest
    print(f"Pipeline: {cfg.forecast_id} | Modo: {outcome.mode}")
    print(f"Versión de datos: {manifest.get('data_version')}")
    print(f"Último corte emitido: {manifest.get('latest_cutoff_date')}")
    print(f"Embargo por horizonte (obs.): {manifest.get('embargo_counts')}")
    print(f"Cruces cuantílicos: {manifest.get('crossing_summary', {}).get('by_model')}")

    print("\n=== Comparación cuantílica (desarrollo vs. holdout) ===")
    cols = [
        "split",
        "horizon_obs",
        "model_id",
        "n_obs",
        "mae_clp",
        "mean_pinball_loss",
        "coverage_80_pct",
        "avg_width_clp",
    ]
    print(art.metrics_overall_df[cols].to_string(index=False))

    if not art.shock_metrics_df.empty:
        print("\n=== Clasificador de shocks |r_5d| > umbral ===")
        scols = [
            "split",
            "model_id",
            "n_obs",
            "brier_score",
            "brier_skill_score",
            "ece",
            "decision_threshold",
            "precision",
            "recall",
            "f1",
        ]
        print(art.shock_metrics_df[scols].to_string(index=False))


if __name__ == "__main__":
    main()
