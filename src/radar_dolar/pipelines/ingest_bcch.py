"""Pipeline diario idempotente de ingesta y normalización del USD/CLP (BCCh).

Flujo (sección 14 del roadmap):
1. Ingesta cruda desde la API del BCCh (guarda snapshot JSON inmutable).
2. Validación de esquema, fechas únicas, valores positivos y lagunas.
3. Fusión idempotente con la serie procesada existente (si existe).
4. Escritura atómica del Parquet normalizado y metadatos solo si pasa validación.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd

from radar_dolar.config import (
    BCCH_USD_OBSERVADO_SERIES_ID,
    DEFAULT_CUTOFF_HOUR,
    DEFAULT_TIMEZONE,
)
from radar_dolar.ingestion import (
    BCCH_SOURCE_NAME,
    BCChAPIError,
    BCChClient,
    BCChCredentials,
)
from radar_dolar.validation import (
    NORMALIZED_COLUMNS,
    ValidationReport,
    validate_and_normalize_series,
)

DEFAULT_RAW_DIR = Path("data/raw/bcch")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_HISTORY_START_DATE = date(2015, 1, 1)
PROCESSED_FILENAME = "usd_clp_observed.parquet"
METADATA_FILENAME = "usd_clp_observed_metadata.json"
QUARANTINE_FILENAME = "usd_clp_observed_quarantine.parquet"


@dataclass(frozen=True)
class HistoryLoadOutcome:
    """Resultado explícito de carga histórica para la UI y scripts."""

    df: pd.DataFrame | None
    metadata: dict[str, Any]
    mode: Literal["live", "processed_fallback", "unavailable"]
    message: str
    error_detail: str | None = None


def _save_raw_history_snapshot(
    payload: dict[str, Any],
    *,
    series_id: str,
    retrieved_at_utc: datetime,
    raw_dir: Path,
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe_series = series_id.replace(".", "_")
    stamp = retrieved_at_utc.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    target = raw_dir / f"history_{safe_series}_{stamp}.json"
    counter = 1
    while target.exists():
        target = raw_dir / f"history_{safe_series}_{stamp}_{counter}.json"
        counter += 1
    target.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def _merge_idempotent(existing_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    """Combina serie procesada previa con observaciones nuevas sin duplicar fechas."""
    combined = pd.concat([existing_df, new_df], ignore_index=True)
    combined["observation_date"] = pd.to_datetime(combined["observation_date"]).dt.date
    combined = (
        combined.drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )
    return combined[list(NORMALIZED_COLUMNS)]


def load_processed_history(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Carga el Parquet normalizado y su archivo de metadatos si existen y son válidos."""
    parquet_path = processed_dir / PROCESSED_FILENAME
    meta_path = processed_dir / METADATA_FILENAME
    if not parquet_path.exists():
        return None
    try:
        df = pd.read_parquet(parquet_path)
        if df.empty or not set(NORMALIZED_COLUMNS).issubset(df.columns):
            return None
        df["observation_date"] = pd.to_datetime(df["observation_date"]).dt.date
        df = df.sort_values("observation_date", ascending=True).reset_index(drop=True)
        metadata: dict[str, Any] = {}
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return df[list(NORMALIZED_COLUMNS)], metadata
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def run_bcch_history_pipeline(
    credentials: BCChCredentials | None = None,
    *,
    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID,
    start_date: date = DEFAULT_HISTORY_START_DATE,
    end_date: date | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
    persist: bool = True,
    client: BCChClient | None = None,
    as_of_utc: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], ValidationReport]:
    """Ejecuta ingesta, validación, fusión idempotente y guardado atómico."""
    creds = credentials if credentials is not None else BCChCredentials.from_mapping()
    active_client = client or BCChClient(creds)
    now_utc = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
    now_local = now_utc.astimezone(ZoneInfo(timezone))
    version = now_utc.strftime("v%Y%m%dT%H%M%SZ")

    raw_df, raw_payload = active_client.fetch_series_history(
        series_id=series_id,
        start_date=start_date,
        end_date=end_date,
        as_of_utc=now_utc,
        timezone=timezone,
    )

    raw_snapshot_name: str | None = None
    if persist:
        with contextlib.suppress(OSError):
            saved_raw = _save_raw_history_snapshot(
                raw_payload,
                series_id=series_id,
                retrieved_at_utc=now_utc,
                raw_dir=raw_dir,
            )
            raw_snapshot_name = saved_raw.name

    normalized_df, quarantine_df, report = validate_and_normalize_series(
        raw_df,
        series_id=series_id,
        source=BCCH_SOURCE_NAME,
        retrieved_at_utc=now_utc,
        version=version,
        timezone=timezone,
        cutoff_hour=cutoff_hour,
    )

    if not report.passed:
        msg = f"La serie {series_id} no pasó la validación de calidad (0 observaciones válidas)."
        raise BCChAPIError(msg)

    existing = load_processed_history(processed_dir=processed_dir) if persist else None
    final_df = _merge_idempotent(existing[0], normalized_df) if existing else normalized_df

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "series_id": series_id,
        "source": BCCH_SOURCE_NAME,
        "unit": "CLP/USD",
        "timezone": timezone,
        "cutoff_hour": cutoff_hour,
        "version": version,
        "retrieved_at_utc": now_utc.isoformat(),
        "retrieved_at_santiago": now_local.isoformat(),
        "raw_snapshot": raw_snapshot_name,
        "total_observations": len(final_df),
        "min_date": final_df["observation_date"].iloc[0].isoformat(),
        "max_date": final_df["observation_date"].iloc[-1].isoformat(),
        "validation": report.to_dict(),
    }

    if persist:
        with contextlib.suppress(OSError):
            processed_dir.mkdir(parents=True, exist_ok=True)
            tmp_parquet = processed_dir / f".{PROCESSED_FILENAME}.tmp"
            final_parquet = processed_dir / PROCESSED_FILENAME
            final_df.to_parquet(tmp_parquet, index=False)
            tmp_parquet.replace(final_parquet)

            tmp_meta = processed_dir / f".{METADATA_FILENAME}.tmp"
            final_meta = processed_dir / METADATA_FILENAME
            tmp_meta.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp_meta.replace(final_meta)

            if not quarantine_df.empty:
                quarantine_df.to_parquet(processed_dir / QUARANTINE_FILENAME, index=False)

    return final_df, metadata, report


def get_usd_clp_history_with_fallback(
    credentials: BCChCredentials | None = None,
    *,
    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID,
    start_date: date = DEFAULT_HISTORY_START_DATE,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
    client: BCChClient | None = None,
) -> HistoryLoadOutcome:
    """Carga el historial USD/CLP en vivo o cae al último Parquet procesado validado."""
    creds = credentials if credentials is not None else BCChCredentials.from_mapping()

    if creds.is_configured:
        try:
            df, metadata, _ = run_bcch_history_pipeline(
                credentials=creds,
                series_id=series_id,
                start_date=start_date,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                timezone=timezone,
                cutoff_hour=cutoff_hour,
                persist=True,
                client=client,
            )
            return HistoryLoadOutcome(
                df=df,
                metadata=metadata,
                mode="live",
                message="Serie histórica actualizada y validada desde la API del BCCh.",
            )
        except BCChAPIError as exc:
            cached = load_processed_history(processed_dir=processed_dir)
            if cached is not None:
                return HistoryLoadOutcome(
                    df=cached[0],
                    metadata=cached[1],
                    mode="processed_fallback",
                    message=(
                        "No se pudo actualizar el historial desde la API del BCCh. "
                        "Se muestra la última serie procesada validada (desactualizada)."
                    ),
                    error_detail=str(exc),
                )
            return HistoryLoadOutcome(
                df=None,
                metadata={},
                mode="unavailable",
                message=(
                    "No se pudo obtener la serie histórica desde el BCCh y no existe "
                    "un archivo procesado local."
                ),
                error_detail=str(exc),
            )

    cached = load_processed_history(processed_dir=processed_dir)
    if cached is not None:
        return HistoryLoadOutcome(
            df=cached[0],
            metadata=cached[1],
            mode="processed_fallback",
            message=(
                "Credenciales BCCh no configuradas en este entorno. Se muestra la última "
                "serie procesada validada (desactualizada)."
            ),
        )

    return HistoryLoadOutcome(
        df=None,
        metadata={},
        mode="unavailable",
        message=(
            "Credenciales BCCh no configuradas y no existe una serie procesada local. "
            "Configura BCCH_TOKEN en .env o .streamlit/secrets.toml."
        ),
    )
