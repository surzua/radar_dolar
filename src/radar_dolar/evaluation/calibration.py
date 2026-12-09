"""Métricas de calibración probabilística, alertas binarias y distribuciones explícitas.

Evalúa:
- Clasificadores de eventos de shock (``|retorno a h obs.| > umbral``): Brier score,
  Brier Skill Score (BSS) vs. tasa base empírica, log-loss, ROC-AUC, PR-AUC, ECE,
  curva de calibración (reliability diagram) y precisión/recobrado/F1 a un umbral
  fijado exclusivamente en desarrollo.
- Distribución explícita (Student-t GARCH): PIT (Probability Integral Transform),
  Brier direccional ``P(r > 0)``, Brier de cola ``P(|r| > umbral)`` y cobertura
  de intervalos nominales 50% y 80%.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def compute_brier_score(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
) -> float:
    """Calcula el Brier score promedio: mean((p - y)^2)."""
    actual = np.asarray(y_true, dtype=float)
    probs = np.asarray(y_prob, dtype=float)
    if actual.size == 0 or actual.shape != probs.shape:
        msg = "y_true y y_prob deben ser no vacíos y tener la misma forma."
        raise ValueError(msg)
    return float(np.mean((probs - actual) ** 2))


def compute_calibration_curve_frame(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_bins: int = 8,
) -> pd.DataFrame:
    """Calcula bins cuantílicos para curva de calibración (reliability diagram)."""
    actual = np.asarray(y_true, dtype=float)
    probs = np.asarray(y_prob, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(probs)
    actual = actual[valid]
    probs = np.clip(probs[valid], 0.0, 1.0)

    if actual.size == 0:
        return pd.DataFrame(
            columns=[
                "bin_id",
                "bin_lower",
                "bin_upper",
                "n_obs",
                "mean_predicted_prob",
                "observed_frequency",
                "abs_gap",
            ]
        )

    eff_bins = max(2, min(n_bins, actual.size // 10 if actual.size >= 20 else 2))
    quantiles = np.linspace(0.0, 1.0, eff_bins + 1)
    edges = np.unique(np.quantile(probs, quantiles))
    if edges.size < 2:
        return pd.DataFrame(
            [
                {
                    "bin_id": 0,
                    "bin_lower": float(probs.min()),
                    "bin_upper": float(probs.max()),
                    "n_obs": int(actual.size),
                    "mean_predicted_prob": float(np.mean(probs)),
                    "observed_frequency": float(np.mean(actual)),
                    "abs_gap": float(abs(np.mean(probs) - np.mean(actual))),
                }
            ]
        )

    rows: list[dict[str, Any]] = []
    for idx in range(edges.size - 1):
        lower = float(edges[idx])
        upper = float(edges[idx + 1])
        if idx == edges.size - 2:
            mask = (probs >= lower) & (probs <= upper)
        else:
            mask = (probs >= lower) & (probs < upper)
        count = int(np.sum(mask))
        if count == 0:
            continue
        mean_pred = float(np.mean(probs[mask]))
        obs_freq = float(np.mean(actual[mask]))
        rows.append(
            {
                "bin_id": len(rows),
                "bin_lower": lower,
                "bin_upper": upper,
                "n_obs": count,
                "mean_predicted_prob": mean_pred,
                "observed_frequency": obs_freq,
                "abs_gap": abs(mean_pred - obs_freq),
            }
        )
    return pd.DataFrame(rows)


def compute_ece(calibration_df: pd.DataFrame) -> float:
    """Calcula Expected Calibration Error (ECE) ponderado por tamaño de bin."""
    if calibration_df.empty:
        return float("nan")
    total = float(calibration_df["n_obs"].sum())
    if total <= 0.0:
        return float("nan")
    weights = calibration_df["n_obs"].to_numpy(dtype=float) / total
    gaps = calibration_df["abs_gap"].to_numpy(dtype=float)
    return float(np.sum(weights * gaps))


def compute_binary_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    decision_threshold: float,
    baseline_brier: float | None = None,
    n_bins: int = 8,
) -> dict[str, Any]:
    """Calcula Brier, BSS, log-loss, ROC-AUC, PR-AUC, ECE y precisión/recobrado."""
    actual = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    n_obs = int(actual.size)
    if n_obs == 0:
        return {
            "n_obs": 0,
            "positive_rate_pct": float("nan"),
            "brier_score": float("nan"),
            "brier_skill_score": float("nan"),
            "log_loss": float("nan"),
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "ece": float("nan"),
            "decision_threshold": float(decision_threshold),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "alert_rate_pct": float("nan"),
        }

    brier = compute_brier_score(actual, probs)
    bss = (
        float(1.0 - (brier / baseline_brier))
        if baseline_brier is not None and math.isfinite(baseline_brier) and baseline_brier > 0.0
        else float("nan")
    )

    has_both_classes = np.unique(actual).size == 2
    ll = float(log_loss(actual, probs, labels=[0, 1]))
    roc = float(roc_auc_score(actual, probs)) if has_both_classes else float("nan")
    pr = float(average_precision_score(actual, probs)) if has_both_classes else float("nan")

    cal_df = compute_calibration_curve_frame(actual, probs, n_bins=n_bins)
    ece = compute_ece(cal_df)

    alerts = probs >= float(decision_threshold)
    tp = int(np.sum(alerts & (actual == 1)))
    fp = int(np.sum(alerts & (actual == 0)))
    fn = int(np.sum((~alerts) & (actual == 1)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float((2.0 * precision * recall) / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )

    return {
        "n_obs": n_obs,
        "positive_rate_pct": float(np.mean(actual) * 100.0),
        "brier_score": brier,
        "brier_skill_score": bss,
        "log_loss": ll,
        "roc_auc": roc,
        "pr_auc": pr,
        "ece": ece,
        "decision_threshold": float(decision_threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "alert_rate_pct": float(np.mean(alerts) * 100.0),
    }


def compute_distribution_calibration_frame(
    predictions_df: pd.DataFrame,
    *,
    shock_threshold_return: float = 0.02,
) -> pd.DataFrame:
    """Evalúa calibración fuera de muestra de distribuciones explícitas (Student-t).

    Verifica si la distribución paramétrica soporta probabilidades de umbral arbitrarias
    mediante:
    - Cobertura empírica de intervalos 50% y 80%.
    - Media y desviación estándar de PIT (ideal Uniforme[0,1]: media 0,50, desv. 0,289).
    - Brier score de ``P(r > 0)`` y ``P(|r| > umbral)`` frente a la tasa climatológica.
    """
    if predictions_df.empty or "dist_family" not in predictions_df.columns:
        return pd.DataFrame()

    subset = predictions_df.loc[
        predictions_df["is_matured"]
        & (predictions_df["split"] != "embargo")
        & (predictions_df["dist_family"] == "student_t")
    ].copy()
    if subset.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (split, horizon_obs, model_id), group in subset.groupby(
        ["split", "horizon_obs", "model_id"], sort=True
    ):
        actual = group["actual_return"].to_numpy(dtype=float)
        df_vals = group["dist_df"].to_numpy(dtype=float)
        loc_vals = group["dist_loc"].to_numpy(dtype=float)
        scale_vals = group["dist_scale"].to_numpy(dtype=float)

        valid = (
            np.isfinite(actual)
            & np.isfinite(df_vals)
            & np.isfinite(loc_vals)
            & np.isfinite(scale_vals)
            & (scale_vals > 0.0)
        )
        if not np.any(valid):
            continue

        actual = actual[valid]
        df_vals = df_vals[valid]
        loc_vals = loc_vals[valid]
        scale_vals = scale_vals[valid]

        pit = stats.t.cdf(actual, df=df_vals, loc=loc_vals, scale=scale_vals)
        cov_50 = float(np.mean((pit >= 0.25) & (pit <= 0.75)) * 100.0)
        cov_80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)) * 100.0)

        prob_up = stats.t.sf(0.0, df=df_vals, loc=loc_vals, scale=scale_vals)
        actual_up = (actual > 0.0).astype(float)
        brier_up = compute_brier_score(actual_up, prob_up)

        prob_abs_th = np.clip(
            stats.t.sf(shock_threshold_return, df=df_vals, loc=loc_vals, scale=scale_vals)
            + stats.t.cdf(-shock_threshold_return, df=df_vals, loc=loc_vals, scale=scale_vals),
            0.0,
            1.0,
        )
        actual_abs_th = (np.abs(actual) > shock_threshold_return).astype(float)
        brier_abs_th = compute_brier_score(actual_abs_th, prob_abs_th)

        # Criterio transparente y conservador para declarar calibración aceptable
        is_calibrated = (abs(cov_80 - 80.0) <= 10.0) and (abs(float(np.mean(pit)) - 0.5) <= 0.08)

        rows.append(
            {
                "split": str(split),
                "horizon_obs": int(horizon_obs),
                "model_id": str(model_id),
                "n_obs": int(actual.size),
                "pit_mean": float(np.mean(pit)),
                "pit_std": float(np.std(pit, ddof=1)) if actual.size > 1 else float("nan"),
                "coverage_50_pct": cov_50,
                "coverage_80_pct": cov_80,
                "brier_up": brier_up,
                "brier_abs_threshold": brier_abs_th,
                "is_calibrated_ok": bool(is_calibrated),
            }
        )

    return pd.DataFrame(rows)
