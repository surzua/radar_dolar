"""Métricas de evaluación puntual y probabilística para el torneo USD/CLP.

Incluye:
- MAE y error absoluto mediano en CLP y en retorno logarítmico (%).
- Pinball loss por cuantil (0.10, 0.50, 0.90) y promedio.
- Cobertura empírica del intervalo [q10, q90] (objetivo nominal 80%) acompañada
  siempre de ancho promedio en CLP y porcentaje relativo.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def pinball_loss(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    quantile: float,
) -> float:
    """Calcula la pérdida pinball promedio para un cuantil ``quantile`` en (0, 1)."""
    if not 0.0 < quantile < 1.0:
        msg = f"quantile debe estar en (0, 1), recibido: {quantile}"
        raise ValueError(msg)
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if actual.size == 0 or actual.shape != pred.shape:
        msg = "y_true y y_pred deben ser no vacíos y tener la misma forma."
        raise ValueError(msg)
    diff = actual - pred
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss))


def compute_metrics_row(df: pd.DataFrame) -> dict[str, Any]:
    """Calcula todas las métricas del roadmap sobre un subconjunto de pronósticos maduros."""
    matured = df.loc[df["is_matured"]].copy() if "is_matured" in df.columns else df.copy()
    n_obs = len(matured)
    if n_obs == 0:
        return {
            "n_obs": 0,
            "mae_clp": float("nan"),
            "median_ae_clp": float("nan"),
            "mae_return_pct": float("nan"),
            "median_ae_return_pct": float("nan"),
            "pinball_q10": float("nan"),
            "pinball_q50": float("nan"),
            "pinball_q90": float("nan"),
            "mean_pinball_loss": float("nan"),
            "coverage_80_pct": float("nan"),
            "avg_width_clp": float("nan"),
            "avg_width_pct": float("nan"),
        }

    abs_err_clp = np.abs(matured["actual_price_clp"].to_numpy() - matured["pred_price_q50"])
    abs_err_ret = np.abs(matured["actual_return"].to_numpy() - matured["pred_return_q50"])

    actual_ret = matured["actual_return"].to_numpy(dtype=float)
    q10_ret = matured["pred_return_q10"].to_numpy(dtype=float)
    q50_ret = matured["pred_return_q50"].to_numpy(dtype=float)
    q90_ret = matured["pred_return_q90"].to_numpy(dtype=float)

    pb10 = pinball_loss(actual_ret, q10_ret, 0.10)
    pb50 = pinball_loss(actual_ret, q50_ret, 0.50)
    pb90 = pinball_loss(actual_ret, q90_ret, 0.90)

    inside = (actual_ret >= q10_ret) & (actual_ret <= q90_ret)
    width_clp = matured["pred_price_q90"].to_numpy() - matured["pred_price_q10"].to_numpy()
    width_pct = (width_clp / matured["reference_price_clp"].to_numpy()) * 100.0

    return {
        "n_obs": n_obs,
        "mae_clp": float(np.mean(abs_err_clp)),
        "median_ae_clp": float(np.median(abs_err_clp)),
        "mae_return_pct": float(np.mean(abs_err_ret) * 100.0),
        "median_ae_return_pct": float(np.median(abs_err_ret) * 100.0),
        "pinball_q10": pb10,
        "pinball_q50": pb50,
        "pinball_q90": pb90,
        "mean_pinball_loss": float((pb10 + pb50 + pb90) / 3.0),
        "coverage_80_pct": float(np.mean(inside) * 100.0),
        "avg_width_clp": float(np.mean(width_clp)),
        "avg_width_pct": float(np.mean(width_pct)),
    }


def compute_metrics_frame(
    predictions_df: pd.DataFrame,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    """Agrega métricas por las columnas indicadas sobre pronósticos maduros no en embargo."""
    if predictions_df.empty:
        return pd.DataFrame()

    matured = predictions_df.loc[
        predictions_df["is_matured"] & (predictions_df["split"] != "embargo")
    ].copy()
    if matured.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for keys, group in matured.groupby(list(group_cols), sort=True, dropna=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        record = dict(zip(group_cols, key_tuple, strict=True))
        record.update(compute_metrics_row(group))
        rows.append(record)

    return pd.DataFrame(rows)
