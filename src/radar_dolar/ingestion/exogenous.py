"""Ingestión oficial BCCh y alineación causal de cobre y dólar global G6 (Etapa 6).

Fuentes verificadas en la API estadística REST del Banco Central de Chile (BCCh):
- Cobre refinado BML (USD/libra, diario): ``F019.PPB.PRE.100.D``.
- Paridades oficiales diarias frente al dólar de EE. UU. (moneda extranjera por 1 USD):
  ``F072.EUR.USD.N.O.D``, ``F072.JPY.USD.N.O.D``, ``F072.GBP.USD.N.O.D``,
  ``F072.CAD.USD.N.O.D``, ``F072.SEK.USD.N.O.D``, ``F072.CHF.USD.N.O.D``.

El índice ``USDG_BCCH_G6`` es una media geométrica ponderada con pesos fijos G6
(base 100 en la primera observación común), construida **sin peso alguno del peso
chileno (CLP)** para evitar endogeneidad mecánica con ``F073.TCO.PRE.Z.D``.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from radar_dolar.config import (
    BCCH_USD_OBSERVADO_SERIES_ID,
    DEFAULT_CUTOFF_HOUR,
    DEFAULT_TIMEZONE,
)
from radar_dolar.ingestion.bcch import (
    BCChAPIError,
    BCChClient,
    BCChCredentials,
)
from radar_dolar.validation import validate_and_normalize_series

BCCH_COPPER_SERIES_ID = "F019.PPB.PRE.100.D"
BCCH_COPPER_SOURCE_NAME = "Banco Central de Chile (BCCh) — Precio del cobre refinado BML"
GLOBAL_USD_INDEX_ID = "USDG_BCCH_G6"
GLOBAL_USD_SOURCE_NAME = "Índice Dólar Global G6 (paridades oficiales BCCh F072, sin CLP)"

BCCH_GLOBAL_USD_PARITY_SERIES: dict[str, str] = {
    "EUR": "F072.EUR.USD.N.O.D",
    "JPY": "F072.JPY.USD.N.O.D",
    "GBP": "F072.GBP.USD.N.O.D",
    "CAD": "F072.CAD.USD.N.O.D",
    "SEK": "F072.SEK.USD.N.O.D",
    "CHF": "F072.CHF.USD.N.O.D",
}

DEFAULT_GLOBAL_USD_WEIGHTS: dict[str, float] = {
    "EUR": 0.576,
    "JPY": 0.136,
    "GBP": 0.119,
    "CAD": 0.091,
    "SEK": 0.042,
    "CHF": 0.036,
}

DEFAULT_EXOGENOUS_RAW_DIR = Path("data/raw/bcch")
DEFAULT_EXOGENOUS_PROCESSED_DIR = Path("data/processed")
DEFAULT_EXOGENOUS_START_DATE = date(2015, 1, 1)
EXOGENOUS_PANEL_FILENAME = "exogenous_market_panel.parquet"
EXOGENOUS_METADATA_FILENAME = "exogenous_market_panel_metadata.json"

PANEL_COLUMNS: tuple[str, ...] = (
    "observation_date",
    "usd_clp",
    "copper_usd_lb",
    "global_usd_index",
    "copper_obs_date",
    "global_usd_obs_date",
    "copper_lag_days",
    "global_usd_lag_days",
    "copper_is_ffilled",
    "global_usd_is_ffilled",
    "series_id",
    "version",
)


@dataclass(frozen=True)
class ExogenousPanelLoadOutcome:
    """Resultado explícito de la carga del panel alineado USD/CLP + Cobre + Dólar Global."""

    df: pd.DataFrame | None
    metadata: dict[str, Any]
    mode: Literal["live", "processed_fallback", "unavailable"]
    message: str
    error_detail: str | None = None


def _normalize_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    raw = dict(DEFAULT_GLOBAL_USD_WEIGHTS if weights is None else weights)
    if not raw:
        msg = "El diccionario de pesos del índice dólar global no puede estar vacío."
        raise ValueError(msg)
    for key, val in raw.items():
        if not math.isfinite(float(val)) or float(val) <= 0.0:
            msg = f"Peso inválido para {key}: {val}"
            raise ValueError(msg)
    total = sum(float(v) for v in raw.values())
    return {str(k).upper(): float(v) / total for k, v in raw.items()}


def _clean_single_series(df: pd.DataFrame, *, value_col: str = "value") -> pd.DataFrame:
    if df.empty or "observation_date" not in df.columns or value_col not in df.columns:
        msg = f"Serie inválida: se requieren columnas observation_date y {value_col}."
        raise ValueError(msg)
    work = df[["observation_date", value_col]].copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = (
        work.dropna(subset=["observation_date", value_col])
        .drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )
    if work.empty or (work[value_col] <= 0).any():
        msg = "La serie debe contener al menos una observación estrictamente positiva."
        raise ValueError(msg)
    return work


def compute_global_usd_g6_index(
    parity_frames: Mapping[str, pd.DataFrame],
    *,
    weights: Mapping[str, float] | None = None,
    base_value: float = 100.0,
    max_ffill_obs: int = 5,
) -> pd.DataFrame:
    """Construye el índice geométrico ``USDG_BCCH_G6`` sin CLP y sin filtración futura.

    Cada paridad debe expresarse como unidades de moneda extranjera por 1 USD (por lo
    que un aumento del índice corresponde a un fortalecimiento global del dólar).
    """
    norm_weights = _normalize_weights(weights)
    missing = [cur for cur in norm_weights if cur not in parity_frames]
    if missing:
        msg = f"Faltan paridades requeridas para USDG_BCCH_G6: {missing}"
        raise ValueError(msg)

    series_by_cur: dict[str, pd.Series] = {}
    for cur in norm_weights:
        cleaned = _clean_single_series(parity_frames[cur])
        series_by_cur[cur] = cleaned.set_index("observation_date")["value"].astype(float)

    wide = pd.DataFrame(series_by_cur).sort_index()
    # Determinar primera fecha con todas las monedas observadas simultáneamente (cero backfill)
    complete_mask = wide.notna().all(axis=1)
    if not complete_mask.any():
        msg = "No existe ninguna fecha común con todas las paridades G6 válidas."
        raise ValueError(msg)
    first_complete_date = wide.index[complete_mask][0]
    wide = wide.loc[wide.index >= first_complete_date].copy()

    was_missing = wide.isna()
    filled = wide.ffill(limit=max(0, int(max_ffill_obs)))
    valid_rows = filled.notna().all(axis=1)
    filled = filled.loc[valid_rows]
    n_imputed = was_missing.loc[valid_rows].sum(axis=1).astype(int)

    if filled.empty:
        msg = "No quedaron observaciones válidas tras alinear las paridades G6."
        raise ValueError(msg)

    base_row = filled.iloc[0]
    log_idx = np.zeros(len(filled), dtype=float)
    for cur, weight in norm_weights.items():
        log_idx += weight * np.log(filled[cur].to_numpy(dtype=float) / float(base_row[cur]))

    index_values = float(base_value) * np.exp(log_idx)
    return pd.DataFrame(
        {
            "observation_date": list(filled.index),
            "value": index_values,
            "n_imputed_components": n_imputed.to_numpy(dtype=int),
            "base_date": first_complete_date.isoformat(),
        }
    )


def align_exogenous_panel(
    usd_clp_df: pd.DataFrame,
    copper_df: pd.DataFrame,
    global_usd_df: pd.DataFrame,
    *,
    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID,
    version: str = "local_panel",
    max_lag_calendar_days: int = 10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Alinea causalmente USD/CLP, Cobre BML e Índice Dólar Global sobre fechas hábiles BCCh.

    Garantía anti-filtración: utiliza ``pd.merge_asof(..., direction="backward")``, por lo que
    una fecha objetivo ``d`` solo puede ver valores de cobre y dólar global con
    ``observation_date <= d`` (nunca valores futuros).
    """
    tco = _clean_single_series(usd_clp_df).rename(columns={"value": "usd_clp"})
    cu = _clean_single_series(copper_df).rename(
        columns={"observation_date": "copper_obs_date", "value": "copper_usd_lb"}
    )
    usdg = _clean_single_series(global_usd_df).rename(
        columns={"observation_date": "global_usd_obs_date", "value": "global_usd_index"}
    )

    tco["_ts"] = pd.to_datetime(tco["observation_date"])
    cu["_ts"] = pd.to_datetime(cu["copper_obs_date"])
    usdg["_ts"] = pd.to_datetime(usdg["global_usd_obs_date"])

    merged = pd.merge_asof(
        tco.sort_values("_ts"),
        cu.sort_values("_ts"),
        on="_ts",
        direction="backward",
    )
    merged = pd.merge_asof(
        merged.sort_values("_ts"),
        usdg.sort_values("_ts"),
        on="_ts",
        direction="backward",
    )

    before_drop = len(merged)
    merged = merged.dropna(subset=["copper_usd_lb", "global_usd_index"]).reset_index(drop=True)
    if merged.empty:
        msg = "No hubo solapamiento temporal válido entre USD/CLP, cobre y dólar global."
        raise ValueError(msg)

    cu_lag = (
        pd.to_datetime(merged["observation_date"]) - pd.to_datetime(merged["copper_obs_date"])
    ).dt.days.astype(int)
    usdg_lag = (
        pd.to_datetime(merged["observation_date"]) - pd.to_datetime(merged["global_usd_obs_date"])
    ).dt.days.astype(int)

    merged["copper_lag_days"] = cu_lag
    merged["global_usd_lag_days"] = usdg_lag
    merged["copper_is_ffilled"] = cu_lag > 0
    merged["global_usd_is_ffilled"] = usdg_lag > 0

    # Descartar filas con rezago extremo que indique quiebre de fuente
    stale_mask = (cu_lag > max_lag_calendar_days) | (usdg_lag > max_lag_calendar_days)
    stale_dropped = int(stale_mask.sum())
    if stale_dropped > 0:
        merged = merged.loc[~stale_mask].reset_index(drop=True)

    merged["series_id"] = series_id
    merged["version"] = version

    panel = merged[list(PANEL_COLUMNS)].copy()
    stats_meta = {
        "input_usd_clp_rows": before_drop,
        "aligned_rows": len(panel),
        "dropped_pre_overlap": before_drop - len(panel) - stale_dropped,
        "dropped_stale_lag": stale_dropped,
        "copper_exact_match_pct": float((~panel["copper_is_ffilled"]).mean() * 100.0),
        "global_usd_exact_match_pct": float((~panel["global_usd_is_ffilled"]).mean() * 100.0),
        "max_copper_lag_days": int(panel["copper_lag_days"].max()),
        "max_global_usd_lag_days": int(panel["global_usd_lag_days"].max()),
        "min_date": panel["observation_date"].iloc[0].isoformat(),
        "max_date": panel["observation_date"].iloc[-1].isoformat(),
    }
    return panel, stats_meta


def _save_raw_exogenous_snapshot(
    payload: dict[str, Any],
    *,
    series_id: str,
    retrieved_at_utc: datetime,
    raw_dir: Path,
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe_series = series_id.replace(".", "_")
    stamp = retrieved_at_utc.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    target = raw_dir / f"exog_{safe_series}_{stamp}.json"
    counter = 1
    while target.exists():
        target = raw_dir / f"exog_{safe_series}_{stamp}_{counter}.json"
        counter += 1
    target.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def load_processed_exogenous_panel(
    processed_dir: Path = DEFAULT_EXOGENOUS_PROCESSED_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Carga el panel exógeno procesado y sus metadatos desde disco si son válidos."""
    parquet_path = processed_dir / EXOGENOUS_PANEL_FILENAME
    meta_path = processed_dir / EXOGENOUS_METADATA_FILENAME
    if not parquet_path.exists():
        return None
    try:
        df = pd.read_parquet(parquet_path)
        if df.empty or not set(PANEL_COLUMNS).issubset(df.columns):
            return None
        for dcol in ("observation_date", "copper_obs_date", "global_usd_obs_date"):
            df[dcol] = pd.to_datetime(df[dcol]).dt.date
        df = df.sort_values("observation_date", ascending=True).reset_index(drop=True)
        metadata: dict[str, Any] = {}
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return df[list(PANEL_COLUMNS)], metadata
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _merge_panel_idempotent(existing_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([existing_df, new_df], ignore_index=True)
    for dcol in ("observation_date", "copper_obs_date", "global_usd_obs_date"):
        combined[dcol] = pd.to_datetime(combined[dcol]).dt.date
    combined = (
        combined.drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )
    return combined[list(PANEL_COLUMNS)]


def run_exogenous_bcch_pipeline(
    usd_clp_df: pd.DataFrame,
    credentials: BCChCredentials | None = None,
    *,
    copper_series_id: str = BCCH_COPPER_SERIES_ID,
    parity_series_map: Mapping[str, str] | None = None,
    global_usd_weights: Mapping[str, float] | None = None,
    start_date: date = DEFAULT_EXOGENOUS_START_DATE,
    end_date: date | None = None,
    raw_dir: Path = DEFAULT_EXOGENOUS_RAW_DIR,
    processed_dir: Path = DEFAULT_EXOGENOUS_PROCESSED_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
    persist: bool = True,
    client: BCChClient | None = None,
    as_of_utc: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Descarga cobre BML y paridades G6 desde BCCh, construye USDG_BCCH_G6 y alinea el panel."""
    creds = credentials if credentials is not None else BCChCredentials.from_mapping()
    active_client = client or BCChClient(creds)
    now_utc = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
    now_local = now_utc.astimezone(ZoneInfo(timezone))
    version = now_utc.strftime("v%Y%m%dT%H%M%SZ")
    series_map = dict(
        BCCH_GLOBAL_USD_PARITY_SERIES if parity_series_map is None else parity_series_map
    )
    norm_weights = _normalize_weights(global_usd_weights)

    # 1. Cobre BML
    raw_cu, payload_cu = active_client.fetch_series_history(
        series_id=copper_series_id,
        start_date=start_date,
        end_date=end_date,
        as_of_utc=now_utc,
        timezone=timezone,
    )
    if persist:
        with contextlib.suppress(OSError):
            _save_raw_exogenous_snapshot(
                payload_cu,
                series_id=copper_series_id,
                retrieved_at_utc=now_utc,
                raw_dir=raw_dir,
            )
    cu_df, _, cu_report = validate_and_normalize_series(
        raw_cu,
        series_id=copper_series_id,
        source=BCCH_COPPER_SOURCE_NAME,
        unit="USD/lb",
        retrieved_at_utc=now_utc,
        version=version,
        timezone=timezone,
        cutoff_hour=cutoff_hour,
    )
    if not cu_report.passed:
        msg = f"La serie de cobre {copper_series_id} no pasó validación."
        raise BCChAPIError(msg)

    # 2. Paridades oficiales G6 (moneda extranjera por 1 USD)
    parity_frames: dict[str, pd.DataFrame] = {}
    parity_validation: dict[str, Any] = {}
    for cur in norm_weights:
        sid = series_map[cur]
        raw_fx, payload_fx = active_client.fetch_series_history(
            series_id=sid,
            start_date=start_date,
            end_date=end_date,
            as_of_utc=now_utc,
            timezone=timezone,
        )
        if persist:
            with contextlib.suppress(OSError):
                _save_raw_exogenous_snapshot(
                    payload_fx,
                    series_id=sid,
                    retrieved_at_utc=now_utc,
                    raw_dir=raw_dir,
                )
        fx_df, _, fx_report = validate_and_normalize_series(
            raw_fx,
            series_id=sid,
            source=f"BCCh — Paridad {cur}/USD",
            unit=f"{cur}/USD",
            retrieved_at_utc=now_utc,
            version=version,
            timezone=timezone,
            cutoff_hour=cutoff_hour,
        )
        if not fx_report.passed:
            msg = f"La paridad {sid} ({cur}/USD) no pasó validación."
            raise BCChAPIError(msg)
        parity_frames[cur] = fx_df
        parity_validation[cur] = {
            "series_id": sid,
            "weight": norm_weights[cur],
            "valid_rows": fx_report.valid_rows,
            "quarantined_rows": fx_report.quarantined_rows,
        }

    usdg_df = compute_global_usd_g6_index(parity_frames, weights=norm_weights)
    panel_df, align_stats = align_exogenous_panel(
        usd_clp_df,
        cu_df,
        usdg_df,
        series_id=BCCH_USD_OBSERVADO_SERIES_ID,
        version=version,
    )

    existing = load_processed_exogenous_panel(processed_dir=processed_dir) if persist else None
    final_panel = _merge_panel_idempotent(existing[0], panel_df) if existing else panel_df

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "version": version,
        "retrieved_at_utc": now_utc.isoformat(),
        "retrieved_at_santiago": now_local.isoformat(),
        "timezone": timezone,
        "cutoff_hour": cutoff_hour,
        "usd_clp_series_id": BCCH_USD_OBSERVADO_SERIES_ID,
        "copper_series_id": copper_series_id,
        "copper_source": BCCH_COPPER_SOURCE_NAME,
        "global_usd_index_id": GLOBAL_USD_INDEX_ID,
        "global_usd_source": GLOBAL_USD_SOURCE_NAME,
        "global_usd_weights": norm_weights,
        "global_usd_base_date": str(usdg_df["base_date"].iloc[0]),
        "copper_validation": cu_report.to_dict(),
        "parity_validation": parity_validation,
        "alignment": align_stats,
        "total_observations": len(final_panel),
        "min_date": final_panel["observation_date"].iloc[0].isoformat(),
        "max_date": final_panel["observation_date"].iloc[-1].isoformat(),
    }

    if persist:
        with contextlib.suppress(OSError):
            processed_dir.mkdir(parents=True, exist_ok=True)
            tmp_parquet = processed_dir / f".{EXOGENOUS_PANEL_FILENAME}.tmp"
            final_parquet = processed_dir / EXOGENOUS_PANEL_FILENAME
            final_panel.to_parquet(tmp_parquet, index=False)
            tmp_parquet.replace(final_parquet)

            tmp_meta = processed_dir / f".{EXOGENOUS_METADATA_FILENAME}.tmp"
            final_meta = processed_dir / EXOGENOUS_METADATA_FILENAME
            tmp_meta.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp_meta.replace(final_meta)

    return final_panel, metadata


def get_exogenous_panel_with_fallback(
    usd_clp_df: pd.DataFrame | None,
    credentials: BCChCredentials | None = None,
    *,
    copper_series_id: str = BCCH_COPPER_SERIES_ID,
    global_usd_weights: Mapping[str, float] | None = None,
    start_date: date = DEFAULT_EXOGENOUS_START_DATE,
    raw_dir: Path = DEFAULT_EXOGENOUS_RAW_DIR,
    processed_dir: Path = DEFAULT_EXOGENOUS_PROCESSED_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
    client: BCChClient | None = None,
) -> ExogenousPanelLoadOutcome:
    """Obtiene el panel USD/CLP + Cobre + Dólar Global en vivo o cae al Parquet procesado."""
    creds = credentials if credentials is not None else BCChCredentials.from_mapping()

    if creds.is_configured and usd_clp_df is not None and not usd_clp_df.empty:
        try:
            panel_df, metadata = run_exogenous_bcch_pipeline(
                usd_clp_df,
                credentials=creds,
                copper_series_id=copper_series_id,
                global_usd_weights=global_usd_weights,
                start_date=start_date,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                timezone=timezone,
                cutoff_hour=cutoff_hour,
                persist=True,
                client=client,
            )
            return ExogenousPanelLoadOutcome(
                df=panel_df,
                metadata=metadata,
                mode="live",
                message=(
                    "Panel alineado USD/CLP + Cobre BML + Dólar Global G6 actualizado desde BCCh."
                ),
            )
        except (BCChAPIError, ValueError) as exc:
            cached = load_processed_exogenous_panel(processed_dir=processed_dir)
            if cached is not None:
                return ExogenousPanelLoadOutcome(
                    df=cached[0],
                    metadata=cached[1],
                    mode="processed_fallback",
                    message=(
                        "No se pudo actualizar el panel exógeno desde el BCCh. Se utiliza la "
                        "última copia procesada local (desactualizada)."
                    ),
                    error_detail=str(exc),
                )
            return ExogenousPanelLoadOutcome(
                df=None,
                metadata={},
                mode="unavailable",
                message=(
                    "No se pudo obtener el panel exógeno desde el BCCh y no existe copia local."
                ),
                error_detail=str(exc),
            )

    cached = load_processed_exogenous_panel(processed_dir=processed_dir)
    if cached is not None:
        return ExogenousPanelLoadOutcome(
            df=cached[0],
            metadata=cached[1],
            mode="processed_fallback",
            message=(
                "Credenciales BCCh no configuradas o serie base no disponible en vivo. "
                "Se utiliza el último panel exógeno procesado local."
            ),
        )

    return ExogenousPanelLoadOutcome(
        df=None,
        metadata={},
        mode="unavailable",
        message=(
            "No hay credenciales BCCh ni panel exógeno procesado local para construir escenarios."
        ),
    )
