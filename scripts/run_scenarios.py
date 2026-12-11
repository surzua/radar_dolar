"""CLI reproducible para ejecutar el pipeline de Etapa 6 (Laboratorio de escenarios)."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from radar_dolar.evaluation import load_scenarios_config
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.pipelines import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_SCENARIOS_ARTIFACTS_DIR,
    get_scenarios_with_fallback,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ingesta cobre BML y paridades G6 desde BCCh, entrena modelos condicionales, "
            "evalúa el backtest walk-forward con embargo y guarda artifacts/scenarios_v1/."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/scenarios_v1.toml"),
        help="Ruta al archivo TOML de configuración congelada de Etapa 6.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_SCENARIOS_ARTIFACTS_DIR,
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
    cfg = load_scenarios_config(args.config)
    creds = BCChCredentials.from_mapping()

    outcome = get_scenarios_with_fallback(
        credentials=creds,
        config=cfg,
        raw_dir=DEFAULT_RAW_DIR,
        processed_dir=DEFAULT_PROCESSED_DIR,
        artifacts_dir=args.artifacts_dir,
        force_recompute=args.force,
        allow_live_retrain=True,
    )
    if outcome.artifacts is None:
        raise SystemExit(f"Error: {outcome.message}")

    art = outcome.artifacts
    man = art.manifest
    print(f"Pipeline: {cfg.scenarios_id} | Modo: {outcome.mode}")
    print(f"Versión de datos: {man.get('data_version')}")
    print(f"Último corte: {man.get('latest_cutoff_date')}")
    print(
        f"Referencias: USD/CLP=${man.get('latest_reference_price_clp', 0.0):.2f} | "
        f"Cobre=US${man.get('latest_reference_copper_usd_lb', 0.0):.4f}/lb | "
        f"USDG={man.get('latest_reference_global_usd_index', 0.0):.2f}"
    )
    print(f"Modelo recomendado por horizonte (dev): {man.get('recommended_model_by_horizon')}")
    print(f"Embargo por horizonte (obs.): {man.get('embargo_counts')}")
    print(f"Cruces cuantílicos: {man.get('crossing_summary', {}).get('by_model')}")

    print("\n=== Métricas por brazo, split y horizonte ===")
    cols = [
        "split",
        "horizon_obs",
        "regime",
        "model_id",
        "n_obs",
        "mae_clp",
        "mean_pinball_loss",
        "coverage_80_pct",
        "avg_width_clp",
    ]
    print(art.metrics_overall_df[cols].to_string(index=False))

    if not art.model_comparison_df.empty:
        print("\n=== Comparaciones pareadas (IC 95% block bootstrap) ===")
        ccols = [
            "split",
            "horizon_obs",
            "comparison_id",
            "n_obs",
            "delta_pinball",
            "ci95_low",
            "ci95_high",
            "pinball_gain_pct",
            "width_reduction_pct",
            "verdict",
        ]
        print(art.model_comparison_df[ccols].to_string(index=False))


if __name__ == "__main__":
    main()
