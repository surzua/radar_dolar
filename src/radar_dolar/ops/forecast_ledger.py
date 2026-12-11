"""Registro prospectivo inmutable (append-only) de pronósticos emitidos y resultados.

Cumple las Secciones 11 y 14 del roadmap:
- Cada pronóstico emitido se congela con su fecha de corte, versión de datos,
  versión de modelo y cuantiles, sellado con hash SHA-256.
- El registro es estrictamente *append-only*: nunca recalcula ni reescribe
  retroactivamente el historial público de pronósticos ya emitidos.
- Al madurar el horizonte (`t + h` observaciones hábiles del BCCh), evalúa
  MAE, pérdida pinball, cobertura 80% y ancho frente al benchmark base.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from radar_dolar.evaluation.metrics import pinball_loss
from radar_dolar.news.availability import map_cutoff_date_to_obs_index

DEFAULT_FORECAST_LEDGER_PATH = Path("artifacts/ops/forecast_ledger.jsonl")
DEFAULT_FORECAST_LEDGER_EVAL_PATH = Path("artifacts/ops/forecast_ledger_eval.parquet")

LEDGER_EVAL_COLUMNS: tuple[str, ...] = (
    "forecast_id",
    "model_id",
    "model_name",
    "model_version",
    "data_version",
    "horizon_obs",
    "cutoff_date",
    "frozen_at_utc",
    "reference_price_clp",
    "pred_return_q10",
    "pred_return_q50",
    "pred_return_q90",
    "pred_price_q10",
    "pred_price_q50",
    "pred_price_q90",
    "status",
    "anchor_obs_date",
    "target_obs_date",
    "actual_price_clp",
    "actual_return",
    "abs_error_clp",
    "pinball_q10",
    "pinball_q50",
    "pinball_q90",
    "mean_pinball_loss",
    "covered_80",
    "interval_width_clp",
    "interval_width_pct",
    "record_sha256",
    "hash_valid",
)


class FrozenForecastEntry(BaseModel):
    """Registro inmutable de un pronóstico emitido antes de observar el desenlace."""

    model_config = ConfigDict(frozen=True)

    frozen_at_utc: datetime
    forecast_id: str
    series_id: str
    data_version: str
    model_id: str
    model_name: str
    model_version: str
    horizon_obs: int = Field(ge=1)
    cutoff_date: date
    reference_price_clp: float = Field(gt=0.0)
    pred_return_q10: float
    pred_return_q50: float
    pred_return_q90: float
    pred_price_q10: float = Field(gt=0.0)
    pred_price_q50: float = Field(gt=0.0)
    pred_price_q90: float = Field(gt=0.0)
    dist_family: str | None = None
    record_sha256: str

    def dedup_key(self) -> tuple[str, str, str, int, date]:
        """Clave única inmutable de emisión."""
        return (
            self.forecast_id,
            self.model_id,
            self.model_version,
            self.horizon_obs,
            self.cutoff_date,
        )

    def core_payload(self) -> dict[str, Any]:
        """Payload canónico protegido por ``record_sha256``."""
        return {
            "forecast_id": self.forecast_id,
            "series_id": self.series_id,
            "data_version": self.data_version,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "horizon_obs": int(self.horizon_obs),
            "cutoff_date": self.cutoff_date.isoformat(),
            "reference_price_clp": round(float(self.reference_price_clp), 6),
            "pred_return_q10": round(float(self.pred_return_q10), 8),
            "pred_return_q50": round(float(self.pred_return_q50), 8),
            "pred_return_q90": round(float(self.pred_return_q90), 8),
            "pred_price_q10": round(float(self.pred_price_q10), 6),
            "pred_price_q50": round(float(self.pred_price_q50), 6),
            "pred_price_q90": round(float(self.pred_price_q90), 6),
            "dist_family": self.dist_family,
        }


def compute_forecast_record_hash(payload: dict[str, Any]) -> str:
    """Calcula el hash SHA-256 determinista del payload canónico de un pronóstico."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_forecast_entry_hash(entry: FrozenForecastEntry) -> bool:
    """Verifica que el contenido sellado coincida exactamente con su SHA-256."""
    return compute_forecast_record_hash(entry.core_payload()) == entry.record_sha256


def verify_forecast_ledger_integrity(
    entries: Sequence[FrozenForecastEntry],
) -> dict[str, Any]:
    """Audita integridad SHA-256 y unicidad de claves en todo el ledger."""
    total = len(entries)
    invalid_hashes = 0
    seen_keys: set[tuple[str, str, str, int, date]] = set()
    duplicate_keys = 0

    for entry in entries:
        if not verify_forecast_entry_hash(entry):
            invalid_hashes += 1
        key = entry.dedup_key()
        if key in seen_keys:
            duplicate_keys += 1
        seen_keys.add(key)

    return {
        "total_entries": total,
        "valid_hashes": total - invalid_hashes,
        "invalid_hashes": invalid_hashes,
        "duplicate_keys": duplicate_keys,
        "is_intact": invalid_hashes == 0 and duplicate_keys == 0,
    }


def load_forecast_ledger(
    ledger_path: Path = DEFAULT_FORECAST_LEDGER_PATH,
) -> list[FrozenForecastEntry]:
    """Carga todas las entradas válidas desde ``forecast_ledger.jsonl``."""
    if not ledger_path.exists():
        return []
    entries: list[FrozenForecastEntry] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            entries.append(FrozenForecastEntry(**json.loads(raw)))
        except (ValidationError, json.JSONDecodeError, ValueError):
            continue
    return entries


def _clean_optional_str(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def freeze_latest_forecasts(
    latest_forecasts_df: pd.DataFrame,
    *,
    ledger_path: Path = DEFAULT_FORECAST_LEDGER_PATH,
    frozen_at_utc: datetime | None = None,
) -> tuple[int, int]:
    """Congela de forma append-only las emisiones nuevas de ``latest_forecasts_df``.

    Retorna ``(nuevas_congeladas, total_en_ledger)``. Nunca modifica registros ya
    existentes en el archivo JSONL.
    """
    existing = load_forecast_ledger(ledger_path)
    if latest_forecasts_df.empty:
        return 0, len(existing)

    now_utc = (frozen_at_utc or datetime.now(UTC)).astimezone(UTC)
    seen_keys = {entry.dedup_key() for entry in existing}
    new_entries: list[FrozenForecastEntry] = []

    work = latest_forecasts_df.sort_values(["cutoff_date", "horizon_obs", "model_id"])
    for row in work.to_dict(orient="records"):
        cutoff_raw = row.get("cutoff_date")
        cutoff_dt = (
            cutoff_raw
            if isinstance(cutoff_raw, date) and not isinstance(cutoff_raw, datetime)
            else pd.to_datetime(cutoff_raw).date()
        )
        ref_price = float(row["reference_price_clp"])
        if not np.isfinite(ref_price) or ref_price <= 0.0:
            continue

        dist_family = _clean_optional_str(row.get("dist_family"))
        core_payload = {
            "forecast_id": str(row.get("forecast_id", "forecast_v1")),
            "series_id": str(row.get("series_id", "F073.TCO.PRE.Z.D")),
            "data_version": str(row.get("data_version", "unknown")),
            "model_id": str(row["model_id"]),
            "model_name": str(row.get("model_name", row["model_id"])),
            "model_version": str(row.get("model_version", "v1")),
            "horizon_obs": int(row["horizon_obs"]),
            "cutoff_date": cutoff_dt.isoformat(),
            "reference_price_clp": round(ref_price, 6),
            "pred_return_q10": round(float(row["pred_return_q10"]), 8),
            "pred_return_q50": round(float(row["pred_return_q50"]), 8),
            "pred_return_q90": round(float(row["pred_return_q90"]), 8),
            "pred_price_q10": round(float(row["pred_price_q10"]), 6),
            "pred_price_q50": round(float(row["pred_price_q50"]), 6),
            "pred_price_q90": round(float(row["pred_price_q90"]), 6),
            "dist_family": dist_family,
        }

        entry = FrozenForecastEntry(
            frozen_at_utc=now_utc,
            forecast_id=core_payload["forecast_id"],
            series_id=core_payload["series_id"],
            data_version=core_payload["data_version"],
            model_id=core_payload["model_id"],
            model_name=core_payload["model_name"],
            model_version=core_payload["model_version"],
            horizon_obs=core_payload["horizon_obs"],
            cutoff_date=cutoff_dt,
            reference_price_clp=core_payload["reference_price_clp"],
            pred_return_q10=core_payload["pred_return_q10"],
            pred_return_q50=core_payload["pred_return_q50"],
            pred_return_q90=core_payload["pred_return_q90"],
            pred_price_q10=core_payload["pred_price_q10"],
            pred_price_q50=core_payload["pred_price_q50"],
            pred_price_q90=core_payload["pred_price_q90"],
            dist_family=dist_family,
            record_sha256=compute_forecast_record_hash(core_payload),
        )
        key = entry.dedup_key()
        if key in seen_keys:
            continue
        new_entries.append(entry)
        seen_keys.add(key)

    if new_entries:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            for entry in new_entries:
                fh.write(entry.model_dump_json() + "\n")

    return len(new_entries), len(existing) + len(new_entries)


def evaluate_forecast_ledger(
    entries: Sequence[FrozenForecastEntry],
    series_df: pd.DataFrame,
) -> pd.DataFrame:
    """Evalúa cada pronóstico congelado contra observaciones posteriores del BCCh."""
    if not entries:
        return pd.DataFrame(columns=list(LEDGER_EVAL_COLUMNS))

    obs_dates: np.ndarray = np.array([], dtype=object)
    prices: np.ndarray = np.array([], dtype=float)
    if not series_df.empty and {"observation_date", "value"}.issubset(series_df.columns):
        work = series_df[["observation_date", "value"]].copy()
        work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
        work = (
            work.drop_duplicates(subset=["observation_date"], keep="last")
            .sort_values("observation_date")
            .reset_index(drop=True)
        )
        obs_dates = work["observation_date"].to_numpy()
        prices = work["value"].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    for entry in entries:
        idx = map_cutoff_date_to_obs_index(entry.cutoff_date, obs_dates)
        width_clp = float(entry.pred_price_q90 - entry.pred_price_q10)
        width_pct = (width_clp / float(entry.reference_price_clp)) * 100.0
        hash_ok = verify_forecast_entry_hash(entry)

        base_row: dict[str, Any] = {
            "forecast_id": entry.forecast_id,
            "model_id": entry.model_id,
            "model_name": entry.model_name,
            "model_version": entry.model_version,
            "data_version": entry.data_version,
            "horizon_obs": int(entry.horizon_obs),
            "cutoff_date": entry.cutoff_date,
            "frozen_at_utc": entry.frozen_at_utc.astimezone(UTC).isoformat(),
            "reference_price_clp": float(entry.reference_price_clp),
            "pred_return_q10": float(entry.pred_return_q10),
            "pred_return_q50": float(entry.pred_return_q50),
            "pred_return_q90": float(entry.pred_return_q90),
            "pred_price_q10": float(entry.pred_price_q10),
            "pred_price_q50": float(entry.pred_price_q50),
            "pred_price_q90": float(entry.pred_price_q90),
            "interval_width_clp": width_clp,
            "interval_width_pct": width_pct,
            "record_sha256": entry.record_sha256,
            "hash_valid": hash_ok,
        }

        if idx is None or (idx + int(entry.horizon_obs)) >= len(prices):
            base_row.update(
                {
                    "status": "pendiente_maduracion",
                    "anchor_obs_date": obs_dates[idx] if idx is not None else None,
                    "target_obs_date": None,
                    "actual_price_clp": float("nan"),
                    "actual_return": float("nan"),
                    "abs_error_clp": float("nan"),
                    "pinball_q10": float("nan"),
                    "pinball_q50": float("nan"),
                    "pinball_q90": float("nan"),
                    "mean_pinball_loss": float("nan"),
                    "covered_80": None,
                }
            )
            rows.append(base_row)
            continue

        anchor_price = float(prices[idx])
        target_price = float(prices[idx + int(entry.horizon_obs)])
        actual_return = float(np.log(target_price / anchor_price))
        abs_err_clp = abs(target_price - float(entry.pred_price_q50))

        pb10 = pinball_loss(np.array([actual_return]), np.array([entry.pred_return_q10]), 0.10)
        pb50 = pinball_loss(np.array([actual_return]), np.array([entry.pred_return_q50]), 0.50)
        pb90 = pinball_loss(np.array([actual_return]), np.array([entry.pred_return_q90]), 0.90)
        covered = bool(entry.pred_return_q10 <= actual_return <= entry.pred_return_q90)

        base_row.update(
            {
                "status": "madurado_prospectivo",
                "anchor_obs_date": obs_dates[idx],
                "target_obs_date": obs_dates[idx + int(entry.horizon_obs)],
                "actual_price_clp": target_price,
                "actual_return": actual_return,
                "abs_error_clp": abs_err_clp,
                "pinball_q10": pb10,
                "pinball_q50": pb50,
                "pinball_q90": pb90,
                "mean_pinball_loss": float((pb10 + pb50 + pb90) / 3.0),
                "covered_80": covered,
            }
        )
        rows.append(base_row)

    out = pd.DataFrame(rows)
    return (
        out[list(LEDGER_EVAL_COLUMNS)]
        .sort_values(
            ["cutoff_date", "horizon_obs", "model_id"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )


def summarize_forecast_ledger(
    eval_df: pd.DataFrame,
    *,
    benchmark_model_id: str = "naive_zero_return",
) -> pd.DataFrame:
    """Agrega métricas prospectivas por horizonte y modelo, comparando vs. benchmark."""
    columns = [
        "horizon_obs",
        "model_id",
        "model_name",
        "n_total",
        "n_matured",
        "n_pending",
        "mae_clp",
        "mean_pinball_loss",
        "pinball_gain_vs_bench_pct",
        "coverage_80_pct",
        "avg_width_clp",
    ]
    if eval_df.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for (horizon, model_id, model_name), group in eval_df.groupby(
        ["horizon_obs", "model_id", "model_name"], sort=True
    ):
        matured = group.loc[group["status"] == "madurado_prospectivo"]
        n_total = len(group)
        n_matured = len(matured)
        n_pending = n_total - n_matured
        if n_matured > 0:
            mae_clp = float(matured["abs_error_clp"].mean())
            mean_pb = float(matured["mean_pinball_loss"].mean())
            cov_80 = float(matured["covered_80"].astype(float).mean() * 100.0)
            avg_width = float(matured["interval_width_clp"].mean())
        else:
            mae_clp = float("nan")
            mean_pb = float("nan")
            cov_80 = float("nan")
            avg_width = float(group["interval_width_clp"].mean())

        rows.append(
            {
                "horizon_obs": int(horizon),
                "model_id": str(model_id),
                "model_name": str(model_name),
                "n_total": n_total,
                "n_matured": n_matured,
                "n_pending": n_pending,
                "mae_clp": mae_clp,
                "mean_pinball_loss": mean_pb,
                "pinball_gain_vs_bench_pct": float("nan"),
                "coverage_80_pct": cov_80,
                "avg_width_clp": avg_width,
            }
        )

    summary = pd.DataFrame(rows)
    bench_map: dict[int, float] = {}
    bench_rows = summary.loc[summary["model_id"] == benchmark_model_id]
    for row in bench_rows.itertuples(index=False):
        if pd.notna(row.mean_pinball_loss) and float(row.mean_pinball_loss) > 0.0:
            bench_map[int(row.horizon_obs)] = float(row.mean_pinball_loss)

    gains: list[float] = []
    for row in summary.itertuples(index=False):
        bench_pb = bench_map.get(int(row.horizon_obs))
        if bench_pb is not None and pd.notna(row.mean_pinball_loss):
            gains.append(((bench_pb - float(row.mean_pinball_loss)) / bench_pb) * 100.0)
        else:
            gains.append(float("nan"))

    summary["pinball_gain_vs_bench_pct"] = gains
    return (
        summary[columns]
        .sort_values(["horizon_obs", "mean_pinball_loss", "model_id"])
        .reset_index(drop=True)
    )


def save_forecast_ledger_eval(
    eval_df: pd.DataFrame,
    eval_path: Path = DEFAULT_FORECAST_LEDGER_EVAL_PATH,
) -> Path:
    """Persiste la evaluación del forecast ledger de forma atómica."""
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = eval_path.with_suffix(".parquet.tmp")
    eval_df.to_parquet(tmp_path, index=False)
    tmp_path.replace(eval_path)
    return eval_path


def load_forecast_ledger_eval(
    eval_path: Path = DEFAULT_FORECAST_LEDGER_EVAL_PATH,
) -> pd.DataFrame:
    """Carga la evaluación precalculada del forecast ledger si existe."""
    if not eval_path.exists():
        return pd.DataFrame(columns=list(LEDGER_EVAL_COLUMNS))
    try:
        df = pd.read_parquet(eval_path)
        for col in ("cutoff_date", "anchor_obs_date", "target_obs_date"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
        return df
    except (OSError, ValueError):
        return pd.DataFrame(columns=list(LEDGER_EVAL_COLUMNS))
