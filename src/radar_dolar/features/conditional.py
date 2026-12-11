"""Ingeniería de variables causales y de escenario condicional para Etapa 6.

Separa explícitamente:
1. Estado causal conocido al corte ``t`` (``X_t``): las 25 variables endógenas USD/CLP
   de Etapa 3 más 12 variables rezagadas de cobre y dólar global G6 (cero filtración).
2. Variables de escenario condicional futuro ``(r_Cu[t, h], r_USDG[t, h])`` sobre la
   ventana ``[t, t+h]``, usadas exclusivamente en modelos condicionales del laboratorio
   (nunca en pronósticos operativos ex ante).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from radar_dolar.features.probabilistic import (
    ACTIVE_FEATURE_COLUMNS,
    build_causal_feature_matrix,
)

EXOGENOUS_LAGGED_FEATURE_COLUMNS: tuple[str, ...] = (
    "copper_ret_1d",
    "copper_ret_5d",
    "copper_ret_20d",
    "copper_vol_20d",
    "copper_dist_ma_20d",
    "usdg_ret_1d",
    "usdg_ret_5d",
    "usdg_ret_20d",
    "usdg_vol_20d",
    "usdg_dist_ma_20d",
    "corr_clp_copper_60d",
    "corr_clp_usdg_60d",
)

ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS: tuple[str, ...] = (
    ACTIVE_FEATURE_COLUMNS + EXOGENOUS_LAGGED_FEATURE_COLUMNS
)

LINEAR_CONDITIONAL_STATE_COLUMNS: tuple[str, ...] = (
    "ewma_vol_lambda94",
    "vol_20d",
    "ret_5d",
    "ret_20d",
    "copper_ret_5d",
    "usdg_ret_5d",
)

SCENARIO_FUTURE_COLUMNS: tuple[str, ...] = (
    "scenario_copper_return",
    "scenario_global_usd_return",
)

SCENARIO_INTERACTION_COLUMNS: tuple[str, ...] = (
    "scenario_cu_x_vol",
    "scenario_usdg_x_vol",
    "scenario_cu_x_usdg",
)

LINEAR_CONDITIONAL_FEATURE_COLUMNS: tuple[str, ...] = (
    SCENARIO_FUTURE_COLUMNS + LINEAR_CONDITIONAL_STATE_COLUMNS + SCENARIO_INTERACTION_COLUMNS
)

LGBM_CONDITIONAL_FEATURE_COLUMNS: tuple[str, ...] = (
    SCENARIO_FUTURE_COLUMNS
    + SCENARIO_INTERACTION_COLUMNS
    + ALL_CAUSAL_EXOGENOUS_STATE_COLUMNS
)

MIN_CONDITIONAL_HISTORY_OBS = 61


def pct_change_to_log_return(pct_change: float) -> float:
    """Convierte variación porcentual (ej. -5.0 para -5%) a retorno logarítmico exacto."""
    val = float(pct_change)
    if not math.isfinite(val) or val <= -100.0:
        msg = f"La variación porcentual debe ser finita y > -100%, recibido: {pct_change}"
        raise ValueError(msg)
    return math.log1p(val / 100.0)


def log_return_to_pct_change(log_ret: float) -> float:
    """Convierte retorno logarítmico a variación porcentual exacta (en puntos porcentuales)."""
    val = float(log_ret)
    if not math.isfinite(val):
        msg = f"El retorno logarítmico debe ser finito, recibido: {log_ret}"
        raise ValueError(msg)
    return math.expm1(val) * 100.0


def build_causal_exogenous_feature_matrix(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Construye la matriz de estado ``X_t`` estrictamente causal para el panel alineado.

    Garantía anti-filtración: la fila ``t`` depende exclusivamente de
    ``observation_date[0..t]``, ``usd_clp[0..t]``, ``copper_usd_lb[0..t]`` y
    ``global_usd_index[0..t]``. Alterar valores en ``t+1..N-1`` no modifica la fila ``t``.
    """
    required = {"observation_date", "usd_clp", "copper_usd_lb", "global_usd_index"}
    if panel_df.empty or not required.issubset(panel_df.columns):
        msg = f"El panel debe contener al menos las columnas {sorted(required)}."
        raise ValueError(msg)

    work = panel_df[["observation_date", "usd_clp", "copper_usd_lb", "global_usd_index"]].copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    for col in ("usd_clp", "copper_usd_lb", "global_usd_index"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = (
        work.dropna(subset=["observation_date", "usd_clp", "copper_usd_lb", "global_usd_index"])
        .drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )
    if work.empty:
        msg = "No quedaron filas válidas en el panel exógeno."
        raise ValueError(msg)

    for col in ("usd_clp", "copper_usd_lb", "global_usd_index"):
        if (work[col] <= 0).any():
            msg = f"La columna {col} debe ser estrictamente positiva."
            raise ValueError(msg)

    base = build_causal_feature_matrix(
        work.rename(columns={"usd_clp": "value"})[["observation_date", "value"]]
    )
    out = base.copy()
    out["usd_clp"] = work["usd_clp"].astype(float)
    out["copper_usd_lb"] = work["copper_usd_lb"].astype(float)
    out["global_usd_index"] = work["global_usd_index"].astype(float)

    log_clp = np.log(out["usd_clp"])
    log_cu = np.log(out["copper_usd_lb"])
    log_usdg = np.log(out["global_usd_index"])

    ret_clp_1d = log_clp.diff(1)
    ret_cu_1d = log_cu.diff(1)
    ret_usdg_1d = log_usdg.diff(1)

    out["copper_ret_1d"] = ret_cu_1d
    out["copper_ret_5d"] = log_cu.diff(5)
    out["copper_ret_20d"] = log_cu.diff(20)
    out["copper_vol_20d"] = ret_cu_1d.rolling(window=20, min_periods=20).std(ddof=1)
    cu_ma_20 = out["copper_usd_lb"].rolling(window=20, min_periods=20).mean()
    out["copper_dist_ma_20d"] = np.log(out["copper_usd_lb"] / cu_ma_20)

    out["usdg_ret_1d"] = ret_usdg_1d
    out["usdg_ret_5d"] = log_usdg.diff(5)
    out["usdg_ret_20d"] = log_usdg.diff(20)
    out["usdg_vol_20d"] = ret_usdg_1d.rolling(window=20, min_periods=20).std(ddof=1)
    usdg_ma_20 = out["global_usd_index"].rolling(window=20, min_periods=20).mean()
    out["usdg_dist_ma_20d"] = np.log(out["global_usd_index"] / usdg_ma_20)

    corr_cu = ret_clp_1d.rolling(window=60, min_periods=30).corr(ret_cu_1d)
    corr_usdg = ret_clp_1d.rolling(window=60, min_periods=30).corr(ret_usdg_1d)
    out["corr_clp_copper_60d"] = corr_cu.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1, 1)
    out["corr_clp_usdg_60d"] = corr_usdg.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1, 1)

    return out


def build_conditional_horizon_dataset(
    feature_df: pd.DataFrame,
    *,
    horizon_obs: int,
) -> pd.DataFrame:
    """Construye pares históricos maduros ``(X_t, r_Cu[t,h], r_USDG[t,h]) -> r_CLP[t,h]``.

    Cada fila ``t`` representa un corte con horizonte ``h`` observaciones hábiles
    ya madurado (``t + h < N``).
    """
    h = int(horizon_obs)
    if h < 1:
        msg = f"horizon_obs debe ser >= 1, recibido: {horizon_obs}"
        raise ValueError(msg)
    n = len(feature_df)
    if n <= h:
        return pd.DataFrame()

    idx_cut = np.arange(0, n - h, dtype=int)
    idx_tgt = idx_cut + h

    p_cut = feature_df["usd_clp"].to_numpy(dtype=float)[idx_cut]
    p_tgt = feature_df["usd_clp"].to_numpy(dtype=float)[idx_tgt]
    cu_cut = feature_df["copper_usd_lb"].to_numpy(dtype=float)[idx_cut]
    cu_tgt = feature_df["copper_usd_lb"].to_numpy(dtype=float)[idx_tgt]
    usdg_cut = feature_df["global_usd_index"].to_numpy(dtype=float)[idx_cut]
    usdg_tgt = feature_df["global_usd_index"].to_numpy(dtype=float)[idx_tgt]

    r_clp = np.log(p_tgt / p_cut)
    r_cu = np.log(cu_tgt / cu_cut)
    r_usdg = np.log(usdg_tgt / usdg_cut)

    df = feature_df.iloc[idx_cut].copy().reset_index(drop=True)
    df["horizon_obs"] = h
    df["cutoff_index"] = idx_cut
    df["target_index"] = idx_tgt
    df["cutoff_date"] = feature_df["observation_date"].iloc[idx_cut].to_numpy()
    df["target_date"] = feature_df["observation_date"].iloc[idx_tgt].to_numpy()
    df["reference_price_clp"] = p_cut
    df["actual_price_clp"] = p_tgt
    df["actual_return"] = r_clp
    df["reference_copper_usd_lb"] = cu_cut
    df["actual_copper_usd_lb"] = cu_tgt
    df["reference_global_usd_index"] = usdg_cut
    df["actual_global_usd_index"] = usdg_tgt
    df["scenario_copper_return"] = r_cu
    df["scenario_global_usd_return"] = r_usdg

    ewma_vol = df["ewma_vol_lambda94"].to_numpy(dtype=float)
    df["scenario_cu_x_vol"] = r_cu * ewma_vol
    df["scenario_usdg_x_vol"] = r_usdg * ewma_vol
    df["scenario_cu_x_usdg"] = r_cu * r_usdg
    return df


def build_single_scenario_feature_vector(
    latest_state: dict[str, float],
    *,
    copper_return: float,
    global_usd_return: float,
    feature_columns: tuple[str, ...],
) -> np.ndarray:
    """Construye el vector 2D (1, F) combinando estado al corte ``X_t`` y escenario supuesto."""
    ewma_vol = float(latest_state.get("ewma_vol_lambda94", 0.008))
    enriched = dict(latest_state)
    enriched["scenario_copper_return"] = float(copper_return)
    enriched["scenario_global_usd_return"] = float(global_usd_return)
    enriched["scenario_cu_x_vol"] = float(copper_return) * ewma_vol
    enriched["scenario_usdg_x_vol"] = float(global_usd_return) * ewma_vol
    enriched["scenario_cu_x_usdg"] = float(copper_return) * float(global_usd_return)

    missing = [col for col in feature_columns if col not in enriched]
    if missing:
        msg = f"Faltan variables de estado para evaluar el escenario: {missing}"
        raise KeyError(msg)

    row = [float(enriched[col]) for col in feature_columns]
    if not all(math.isfinite(val) for val in row):
        msg = "El vector de estado/escenario contiene valores no finitos."
        raise ValueError(msg)
    return np.asarray([row], dtype=float)
