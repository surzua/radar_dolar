"""Motor de backtest cronológico sin filtración temporal y con embargo explícito.

Garantías implementadas (sección 6 del roadmap):
- En el corte ``t``, los modelos reciben exclusivamente retornos históricos
  ``log(P[s+h] / P[s])`` ya madurados (``s + h <= t``).
- Separación cronológica estricta entre ``development`` y ``holdout`` definida
  por ``development_end_date``.
- Embargo de ``h`` observaciones entre ``development`` y ``holdout``: cualquier
  corte ``t <= dev_end_idx`` cuyo objetivo ``t + h > dev_end_idx`` se marca como
  ``embargo`` y queda excluido de las métricas de desarrollo y periodo final.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from radar_dolar.config import BCCH_USD_OBSERVADO_SERIES_ID, DEFAULT_HORIZONS_OBS
from radar_dolar.evaluation.metrics import compute_metrics_frame
from radar_dolar.forecasts import (
    BenchmarkModel,
    NaiveZeroReturnBenchmark,
    RollingMedianEmpiricalBenchmark,
)

DEFAULT_TOURNAMENT_CONFIG_PATH = Path("configs/tournament_v1.toml")


@dataclass(frozen=True)
class TournamentConfig:
    """Configuración versionada y congelada de un torneo retrospectivo."""

    tournament_id: str = "tournament_v1"
    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID
    horizons_obs: tuple[int, ...] = DEFAULT_HORIZONS_OBS
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    rolling_window_obs: int = 252
    min_warmup_obs: int = 252
    development_end_date: date = date(2024, 12, 31)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["development_end_date"] = self.development_end_date.isoformat()
        payload["horizons_obs"] = list(self.horizons_obs)
        payload["quantiles"] = list(self.quantiles)
        return payload


@dataclass(frozen=True)
class TournamentResult:
    """Artefactos en memoria producidos por una corrida completa del torneo."""

    config: TournamentConfig
    data_version: str
    predictions_df: pd.DataFrame
    metrics_overall_df: pd.DataFrame
    metrics_by_year_df: pd.DataFrame
    embargo_counts: dict[int, int]


def load_tournament_config(
    path: Path = DEFAULT_TOURNAMENT_CONFIG_PATH,
) -> TournamentConfig:
    """Carga la configuración congelada del torneo desde TOML."""
    if not path.exists():
        return TournamentConfig()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return TournamentConfig(
        tournament_id=str(data.get("tournament_id", "tournament_v1")),
        series_id=str(data.get("series_id", BCCH_USD_OBSERVADO_SERIES_ID)),
        horizons_obs=tuple(int(h) for h in data.get("horizons_obs", DEFAULT_HORIZONS_OBS)),
        quantiles=tuple(float(q) for q in data.get("quantiles", (0.10, 0.50, 0.90))),
        rolling_window_obs=int(data.get("rolling_window_obs", 252)),
        min_warmup_obs=int(data.get("min_warmup_obs", 252)),
        development_end_date=date.fromisoformat(
            str(data.get("development_end_date", "2024-12-31"))
        ),
    )


def _default_models_for_config(config: TournamentConfig) -> tuple[BenchmarkModel, ...]:
    return (
        NaiveZeroReturnBenchmark(rolling_window_obs=config.rolling_window_obs),
        RollingMedianEmpiricalBenchmark(rolling_window_obs=config.rolling_window_obs),
    )


def _assign_split(
    *,
    cutoff_idx: int,
    target_idx: int,
    dev_end_idx: int,
) -> str:
    if dev_end_idx < 0:
        return "holdout"
    if cutoff_idx <= dev_end_idx and target_idx <= dev_end_idx:
        return "development"
    if cutoff_idx <= dev_end_idx < target_idx:
        return "embargo"
    return "holdout"


def run_benchmark_backtest(
    series_df: pd.DataFrame,
    *,
    config: TournamentConfig | None = None,
    models: Sequence[BenchmarkModel] | None = None,
    data_version: str | None = None,
) -> TournamentResult:
    """Ejecuta el backtest cronológico para todos los horizontes y modelos benchmark."""
    cfg = config or TournamentConfig()
    active_models = tuple(models) if models is not None else _default_models_for_config(cfg)

    if series_df.empty:
        msg = "La serie histórica está vacía; no se puede ejecutar el torneo."
        raise ValueError(msg)

    work = series_df.copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    work = (
        work.drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )

    dates = work["observation_date"].to_numpy()
    prices = work["value"].to_numpy(dtype=float)
    n_total = len(prices)

    resolved_data_version = (
        data_version
        if data_version is not None
        else (
            str(work["version"].iloc[-1])
            if "version" in work.columns and not work["version"].isna().all()
            else "unknown"
        )
    )

    dev_indices = np.where(dates <= cfg.development_end_date)[0]
    dev_end_idx = int(dev_indices[-1]) if dev_indices.size > 0 else -1

    records: list[dict[str, Any]] = []
    embargo_counts: dict[int, int] = {}

    for horizon in cfg.horizons_obs:
        if horizon <= 0:
            msg = f"Horizonte debe ser positivo, recibido: {horizon}"
            raise ValueError(msg)

        # Retornos logarítmicos r[s] = log(P[s + h] / P[s]), maduran en el índice s + h.
        if n_total <= horizon:
            embargo_counts[horizon] = 0
            continue

        horizon_returns = np.log(prices[horizon:] / prices[:-horizon])
        first_cutoff = cfg.min_warmup_obs + horizon - 1
        embargo_cutoffs = 0

        for cutoff_idx in range(first_cutoff, n_total):
            target_idx = cutoff_idx + horizon
            is_matured = target_idx < n_total
            split = _assign_split(
                cutoff_idx=cutoff_idx,
                target_idx=target_idx,
                dev_end_idx=dev_end_idx,
            )
            if split == "embargo" and is_matured:
                embargo_cutoffs += 1

            # Solo retornos con s + h <= cutoff_idx -> s <= cutoff_idx - h.
            matured_end_exclusive = cutoff_idx - horizon + 1
            past_matured = horizon_returns[:matured_end_exclusive]

            ref_price = float(prices[cutoff_idx])
            cutoff_date = dates[cutoff_idx]
            target_date = dates[target_idx] if is_matured else None
            actual_price = float(prices[target_idx]) if is_matured else float("nan")
            actual_return = (
                float(math.log(actual_price / ref_price)) if is_matured else float("nan")
            )

            for model in active_models:
                fc = model.predict(
                    reference_price_clp=ref_price,
                    past_matured_returns=past_matured,
                )
                records.append(
                    {
                        "tournament_id": cfg.tournament_id,
                        "series_id": cfg.series_id,
                        "data_version": resolved_data_version,
                        "model_id": fc.model_id,
                        "model_name": model.display_name,
                        "model_version": fc.model_version,
                        "horizon_obs": horizon,
                        "cutoff_index": cutoff_idx,
                        "cutoff_date": cutoff_date,
                        "target_date": target_date,
                        "cutoff_year": cutoff_date.year,
                        "split": split,
                        "is_matured": is_matured,
                        "n_train_returns": int(past_matured.size),
                        "reference_price_clp": ref_price,
                        "pred_return_q10": fc.pred_return_q10,
                        "pred_return_q50": fc.pred_return_q50,
                        "pred_return_q90": fc.pred_return_q90,
                        "pred_price_q10": fc.pred_price_q10,
                        "pred_price_q50": fc.pred_price_q50,
                        "pred_price_q90": fc.pred_price_q90,
                        "actual_price_clp": actual_price,
                        "actual_return": actual_return,
                    }
                )

        embargo_counts[horizon] = embargo_cutoffs

    predictions_df = pd.DataFrame(records)
    metrics_overall_df = compute_metrics_frame(
        predictions_df,
        group_cols=("split", "horizon_obs", "model_id", "model_name"),
    )
    metrics_by_year_df = compute_metrics_frame(
        predictions_df,
        group_cols=("split", "cutoff_year", "horizon_obs", "model_id", "model_name"),
    )

    return TournamentResult(
        config=cfg,
        data_version=resolved_data_version,
        predictions_df=predictions_df,
        metrics_overall_df=metrics_overall_df,
        metrics_by_year_df=metrics_by_year_df,
        embargo_counts=embargo_counts,
    )
