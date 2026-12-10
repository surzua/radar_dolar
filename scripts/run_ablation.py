"""CLI reproducible del experimento Ablation (Etapa 5: ¿Aportan las noticias?)."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from radar_dolar.evaluation import DEFAULT_ABLATION_CONFIG_PATH, load_ablation_config
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.pipelines import (
    DEFAULT_ABLATION_ARTIFACTS_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    get_ablation_with_fallback,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta el experimento Ablation (Baseline vs. Financieras vs. Financieras + Texto), "
            "auditoría humana estratificada y registro prospectivo congelado."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_ABLATION_CONFIG_PATH,
        help="Ruta a la configuración congelada TOML de Etapa 5.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "local_rule", "gemini", "openai_compatible"],
        default="auto",
        help=(
            "Backend extractor a emplear ('auto' detecta GEMINI_API_KEY / LLM_BASE_URL "
            "y cae a baseline local sin costo)."
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ABLATION_ARTIFACTS_DIR,
        help="Directorio de salida para artefactos Parquet/JSON.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza recálculo aunque existan artefactos vigentes.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    cfg = load_ablation_config(args.config)
    creds = BCChCredentials.from_mapping()

    outcome = get_ablation_with_fallback(
        credentials=creds,
        config=cfg,
        backend=args.backend,
        raw_dir=DEFAULT_RAW_DIR,
        processed_dir=DEFAULT_PROCESSED_DIR,
        artifacts_dir=args.artifacts_dir,
        force_recompute=args.force,
    )
    if outcome.artifacts is None:
        raise SystemExit(f"Error: {outcome.message}")

    art = outcome.artifacts
    man = art.manifest
    ext = man.get("extraction", {})
    aud = man.get("audit", {})
    print(f"Experimento: {cfg.ablation_id} | Modo: {outcome.mode}")
    print(
        f"Extractor: {ext.get('model_version')} | Prompt: {ext.get('prompt_version')} "
        f"({ext.get('prompt_sha256')}) | Tasa: {ext.get('extraction_rate_pct')}% | "
        f"Coste: ${ext.get('total_cost_usd', 0.0):.4f} USD"
    )
    print(
        f"Auditoría humana (n={aud.get('n_audited', 0)}): "
        f"tema={aud.get('topic_agreement_pct')}% (κ={aud.get('topic_cohens_kappa')}), "
        f"dirección={aud.get('direction_agreement_pct')}% (κ={aud.get('direction_cohens_kappa')})"
    )
    print(
        "\n=== Comparación Ablation cuantílica (Δ Pinball: Financieras+Texto vs. Financieras) ==="
    )
    cols = [
        "split",
        "horizon_obs",
        "n_obs",
        "n_events_in_split",
        "pinball_baseline_rw",
        "pinball_financial_only",
        "pinball_financial_plus_text",
        "delta_pinball_vs_financial",
        "ci95_low_vs_financial",
        "ci95_high_vs_financial",
        "verdict_vs_financial",
    ]
    print(art.ablation_comparison_df[cols].to_string(index=False))

    if not art.shock_comparison_df.empty:
        print("\n=== Comparación Ablation alertas de shock (Δ Brier: Texto vs. Financieras) ===")
        print(art.shock_comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
