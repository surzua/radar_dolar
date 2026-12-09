"""CLI para ejecutar la ingesta diaria idempotente del dólar observado (BCCh)."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from radar_dolar.config import DEFAULT_SETTINGS
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.pipelines import (
    DEFAULT_HISTORY_START_DATE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    run_bcch_history_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingesta diaria idempotente y validación del USD/CLP observado (BCCh)."
    )
    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
        default=DEFAULT_HISTORY_START_DATE,
        help="Fecha inicial en formato YYYY-MM-DD (por defecto: 2015-01-01).",
    )
    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        default=None,
        help="Fecha final en formato YYYY-MM-DD (por defecto: hoy en America/Santiago).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directorio para snapshots crudos inmutables.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directorio para la serie normalizada Parquet y metadatos.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    creds = BCChCredentials.from_mapping()
    if not creds.is_configured:
        raise SystemExit("Error: configura BCCH_TOKEN (o BCCH_USER y BCCH_PASSWORD) en .env.")

    df, metadata, report = run_bcch_history_pipeline(
        credentials=creds,
        series_id=DEFAULT_SETTINGS.series_id,
        start_date=args.start_date,
        end_date=args.end_date,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        timezone=DEFAULT_SETTINGS.timezone,
        cutoff_hour=DEFAULT_SETTINGS.cutoff_hour,
    )
    print(f"Serie: {metadata['series_id']} ({metadata['version']})")
    print(f"Rango: {metadata['min_date']} -> {metadata['max_date']} ({len(df)} observaciones)")
    print(
        f"Calidad: válidas={report.valid_rows}, cuarentena={report.quarantined_rows}, "
        f"duplicados={report.duplicate_dates_removed}, "
        f"días hábiles sin dato={report.missing_weekdays_count}"
    )


if __name__ == "__main__":
    main()
