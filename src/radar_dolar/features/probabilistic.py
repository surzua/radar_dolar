"""Ingeniería de variables causales y catálogo de disponibilidad para Etapa 3.

Todas las variables activas se calculan exclusivamente con observaciones ``P[0..t]``
y fechas de calendario conocidas en el corte ``t`` (18:00 America/Santiago), sin
filtración temporal. Las series exógenas y macroeconómicas revisables quedan
registradas explícitamente en el catálogo con su estado y restricciones de *vintages*.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd

from radar_dolar.config import BCCH_USD_OBSERVADO_SERIES_ID

BCCH_SOURCE_LABEL = f"BCCh ({BCCH_USD_OBSERVADO_SERIES_ID})"
BCCH_AVAILABILITY_RULE = (
    "Valor publicado disponible en o antes del corte 18:00 America/Santiago del día hábil t."
)


@dataclass(frozen=True)
class FeatureSpec:
    """Especificación auditable de procedencia, rezago y disponibilidad de una variable."""

    name: str
    group: str
    description: str
    source: str
    frequency: str
    publication_lag: str
    availability_rule: str
    revisable: bool
    status: Literal[
        "active",
        "active_stage6",
        "planned_pending_verification",
        "excluded_no_vintages",
    ]


ACTIVE_FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="ret_1d",
        group="Retornos rezagados",
        description="Retorno logarítmico de 1 observación hábil: log(P[t] / P[t-1]).",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="ret_2d",
        group="Retornos rezagados",
        description="Retorno logarítmico de 2 observaciones hábiles: log(P[t] / P[t-2]).",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="ret_5d",
        group="Retornos rezagados",
        description="Retorno logarítmico semanal (5 observaciones hábiles).",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="ret_10d",
        group="Retornos rezagados",
        description="Retorno logarítmico quincenal (10 observaciones hábiles).",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="ret_20d",
        group="Retornos rezagados",
        description="Retorno logarítmico mensual (20 observaciones hábiles).",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="ret_60d",
        group="Retornos rezagados",
        description="Retorno logarítmico trimestral (60 observaciones hábiles).",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="abs_ret_1d",
        group="Magnitud de shocks",
        description="Magnitud absoluta del retorno de 1 observación: |ret_1d|.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="abs_ret_5d",
        group="Magnitud de shocks",
        description="Magnitud absoluta del retorno de 5 observaciones: |ret_5d|.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="vol_5d",
        group="Volatilidad realizada",
        description="Desviación estándar móvil de retornos diarios en 5 observaciones.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="vol_10d",
        group="Volatilidad realizada",
        description="Desviación estándar móvil de retornos diarios en 10 observaciones.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="vol_20d",
        group="Volatilidad realizada",
        description="Desviación estándar móvil de retornos diarios en 20 observaciones.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="vol_60d",
        group="Volatilidad realizada",
        description="Desviación estándar móvil de retornos diarios en 60 observaciones.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="vol_ratio_5_20",
        group="Volatilidad realizada",
        description="Razón de régimen de volatilidad corto vs. medio plazo: vol_5d / vol_20d.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="ewma_vol_lambda94",
        group="Volatilidad realizada",
        description="Volatilidad exponencial causal RiskMetrics (lambda = 0,94).",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="range_20d",
        group="Rangos móviles",
        description="Amplitud logarítmica máximo/mínimo de las últimas 20 observaciones.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="range_60d",
        group="Rangos móviles",
        description="Amplitud logarítmica máximo/mínimo de las últimas 60 observaciones.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="pos_in_range_20d",
        group="Rangos móviles",
        description="Posición relativa de P[t] dentro del rango [min, max] de 20 observaciones.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="dist_ma_20d",
        group="Rangos móviles",
        description="Desviación logarítmica de P[t] respecto a su media móvil de 20 obs.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="dist_ma_60d",
        group="Rangos móviles",
        description="Desviación logarítmica de P[t] respecto a su media móvil de 60 obs.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule=BCCH_AVAILABILITY_RULE,
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="day_of_week",
        group="Calendario",
        description="Día de la semana de la fecha de corte (0 = lunes, ..., 4 = viernes).",
        source="Calendario Chile (determinista)",
        frequency="Diaria",
        publication_lag="Conocida ex ante",
        availability_rule="Fecha exacta de la observación t.",
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="day_of_month",
        group="Calendario",
        description="Día del mes de la fecha de corte (1 a 31).",
        source="Calendario Chile (determinista)",
        frequency="Diaria",
        publication_lag="Conocida ex ante",
        availability_rule="Fecha exacta de la observación t.",
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="month_sin",
        group="Calendario",
        description="Codificación cíclica seno del mes calendario.",
        source="Calendario Chile (determinista)",
        frequency="Diaria",
        publication_lag="Conocida ex ante",
        availability_rule="Fecha exacta de la observación t.",
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="month_cos",
        group="Calendario",
        description="Codificación cíclica coseno del mes calendario.",
        source="Calendario Chile (determinista)",
        frequency="Diaria",
        publication_lag="Conocida ex ante",
        availability_rule="Fecha exacta de la observación t.",
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="is_month_end_window",
        group="Calendario",
        description="Indicador binario de ventana de cierre/inicio de mes (día >= 25 o <= 3).",
        source="Calendario Chile (determinista)",
        frequency="Diaria",
        publication_lag="Conocida ex ante",
        availability_rule="Fecha exacta de la observación t.",
        revisable=False,
        status="active",
    ),
    FeatureSpec(
        name="days_since_prev_obs",
        group="Calendario",
        description="Días calendario transcurridos desde la observación hábil previa.",
        source=BCCH_SOURCE_LABEL,
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. al corte t",
        availability_rule="Diferencia de fechas conocidas en t y t-1.",
        revisable=False,
        status="active",
    ),
)

PLANNED_EXOGENOUS_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="copper_return_1d",
        group="Exógenas verificadas (Etapa 6)",
        description="Variación diaria del precio del cobre refinado BML (USD/libra).",
        source="BCCh (F019.PPB.PRE.100.D — BML / Cochilco)",
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. en calendario BCCh (cierre BML Londres ~12:30 UTC)",
        availability_rule=(
            "Publicada por BCCh junto al dólar observado en la misma fecha de vigencia; "
            "alineada causalmente por merge_asof backward sin filtración futura."
        ),
        revisable=False,
        status="active_stage6",
    ),
    FeatureSpec(
        name="broad_usd_return_1d",
        group="Exógenas verificadas (Etapa 6)",
        description=(
            "Variación diaria del Índice Dólar Global G6 sin CLP (USDG_BCCH_G6, "
            "canasta geométrica EUR/JPY/GBP/CAD/SEK/CHF)."
        ),
        source="BCCh (paridades F072.{EUR,JPY,GBP,CAD,SEK,CHF}.USD.N.O.D)",
        frequency="Diaria (días hábiles Chile)",
        publication_lag="0 obs. en calendario BCCh (publicada junto al dólar observado)",
        availability_rule=(
            "Construida exclusivamente desde paridades extranjeras por 1 USD (0% CLP); "
            "alineada causalmente por merge_asof backward sin rezago semanal."
        ),
        revisable=False,
        status="active_stage6",
    ),
    FeatureSpec(
        name="peer_fx_basket_return_1d",
        group="Exógenas candidatas",
        description="Retorno diario de monedas comparables LatAm (BRL, MXN, PEN).",
        source="Por verificar (bancos centrales / fuente abierta)",
        frequency="Diaria",
        publication_lag=">= 1 día hábil si cierre posterior al corte",
        availability_rule="Solo cierres disponibles antes de las 18:00 America/Santiago.",
        revisable=False,
        status="planned_pending_verification",
    ),
    FeatureSpec(
        name="rate_spread_cl_us",
        group="Exógenas candidatas",
        description="Diferencial de tasas de política / soberanas Chile vs. EE. UU.",
        source="BCCh / Reserva Federal (pendiente de verificación de serie diaria)",
        frequency="Diaria / por reunión",
        publication_lag="Fecha efectiva del comunicado o publicación de tasa",
        availability_rule="Usar fecha de anuncio oficial, sin anticipar decisiones.",
        revisable=False,
        status="planned_pending_verification",
    ),
    FeatureSpec(
        name="macro_monthly_imacec_cpi",
        group="Macro mensual revisable",
        description="Indicadores macro mensuales (IMACEC, IPC, balanza comercial).",
        source="BCCh / INE (sin vintages históricos completos en este repositorio)",
        frequency="Mensual",
        publication_lag="1–5 semanas según calendario oficial de publicación",
        availability_rule=(
            "Excluida de conclusiones estrictas mientras no existan vintages históricos "
            "para evitar sesgo por revisiones posteriores."
        ),
        revisable=True,
        status="excluded_no_vintages",
    ),
)

FEATURE_CATALOG: tuple[FeatureSpec, ...] = ACTIVE_FEATURE_SPECS + PLANNED_EXOGENOUS_SPECS
ACTIVE_FEATURE_COLUMNS: tuple[str, ...] = tuple(spec.name for spec in ACTIVE_FEATURE_SPECS)
MIN_FEATURE_HISTORY_OBS = 61


def feature_catalog_to_dataframe() -> pd.DataFrame:
    """Devuelve el catálogo completo de variables como DataFrame auditable."""
    return pd.DataFrame([asdict(spec) for spec in FEATURE_CATALOG])


def _compute_ewma_volatility(log_returns_1d: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """Calcula volatilidad EWMA estrictamente causal sobre retornos logarítmicos diarios."""
    n = len(log_returns_1d)
    vol = np.full(n, np.nan, dtype=float)
    var = np.nan
    for idx in range(n):
        ret = log_returns_1d[idx]
        if not math.isfinite(ret):
            continue
        if not math.isfinite(var):
            # Inicialización conservadora con la varianza de la primera observación válida
            var = max(ret * ret, 1e-8)
        else:
            var = lam * var + (1.0 - lam) * (ret * ret)
        vol[idx] = math.sqrt(max(var, 1e-12))
    return vol


def build_causal_feature_matrix(series_df: pd.DataFrame) -> pd.DataFrame:
    """Construye matriz de features causales alineada por índice cronológico.

    Garantía anti-filtración: la fila ``t`` depende únicamente de ``observation_date[0..t]``
    y ``value[0..t]``. Modificar precios o fechas en ``t+1..N-1`` no altera la fila ``t``.
    """
    if series_df.empty:
        msg = "No se pueden construir features sobre una serie vacía."
        raise ValueError(msg)

    work = series_df[["observation_date", "value"]].copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = (
        work.dropna(subset=["observation_date", "value"])
        .drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )

    prices = work["value"].astype(float)
    if (prices <= 0).any():
        msg = "Todos los precios deben ser estrictamente positivos para calcular retornos log."
        raise ValueError(msg)

    log_price = np.log(prices)
    ret_1d = log_price.diff(1)

    features = pd.DataFrame(index=work.index)
    features["observation_date"] = work["observation_date"]
    features["value"] = prices

    # 1. Retornos rezagados
    features["ret_1d"] = ret_1d
    features["ret_2d"] = log_price.diff(2)
    features["ret_5d"] = log_price.diff(5)
    features["ret_10d"] = log_price.diff(10)
    features["ret_20d"] = log_price.diff(20)
    features["ret_60d"] = log_price.diff(60)

    # 2. Magnitud de shocks recientes
    features["abs_ret_1d"] = features["ret_1d"].abs()
    features["abs_ret_5d"] = features["ret_5d"].abs()

    # 3. Volatilidad realizada y EWMA
    features["vol_5d"] = ret_1d.rolling(window=5, min_periods=5).std(ddof=1)
    features["vol_10d"] = ret_1d.rolling(window=10, min_periods=10).std(ddof=1)
    features["vol_20d"] = ret_1d.rolling(window=20, min_periods=20).std(ddof=1)
    features["vol_60d"] = ret_1d.rolling(window=60, min_periods=60).std(ddof=1)
    features["vol_ratio_5_20"] = features["vol_5d"] / (features["vol_20d"] + 1e-8)
    features["ewma_vol_lambda94"] = _compute_ewma_volatility(ret_1d.to_numpy(dtype=float))

    # 4. Rangos móviles y posición relativa
    roll_max_20 = prices.rolling(window=20, min_periods=20).max()
    roll_min_20 = prices.rolling(window=20, min_periods=20).min()
    roll_max_60 = prices.rolling(window=60, min_periods=60).max()
    roll_min_60 = prices.rolling(window=60, min_periods=60).min()
    roll_mean_20 = prices.rolling(window=20, min_periods=20).mean()
    roll_mean_60 = prices.rolling(window=60, min_periods=60).mean()

    features["range_20d"] = np.log(roll_max_20 / roll_min_20)
    features["range_60d"] = np.log(roll_max_60 / roll_min_60)

    span_20 = roll_max_20 - roll_min_20
    pos_20 = np.where(span_20 > 1e-12, (prices - roll_min_20) / span_20, 0.5)
    pos_20 = np.where(roll_max_20.notna(), pos_20, np.nan)
    features["pos_in_range_20d"] = pos_20

    features["dist_ma_20d"] = np.log(prices / roll_mean_20)
    features["dist_ma_60d"] = np.log(prices / roll_mean_60)

    # 5. Calendario determinista
    dt_index = pd.to_datetime(work["observation_date"])
    features["day_of_week"] = dt_index.dt.dayofweek.astype(float)
    features["day_of_month"] = dt_index.dt.day.astype(float)
    month_angle = 2.0 * math.pi * (dt_index.dt.month.astype(float) / 12.0)
    features["month_sin"] = np.sin(month_angle)
    features["month_cos"] = np.cos(month_angle)
    features["is_month_end_window"] = ((dt_index.dt.day >= 25) | (dt_index.dt.day <= 3)).astype(
        float
    )

    day_gaps = dt_index.diff().dt.days.astype(float)
    features["days_since_prev_obs"] = day_gaps.fillna(1.0).clip(lower=1.0, upper=15.0)

    return features
