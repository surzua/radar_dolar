"""Modelos benchmark deterministas para pronósticos puntuales y por cuantiles.

Todos los modelos operan en retorno logarítmico ``log(P[t+h] / P[t])`` usando
exclusivamente retornos históricos ya madurados antes o en el corte ``t``, y
traducen cuantiles de retorno a niveles mediante ``P[t] * exp(q)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class BenchmarkForecast:
    """Pronóstico probabilístico emitido en un corte para un horizonte dado."""

    model_id: str
    model_version: str
    pred_return_q10: float
    pred_return_q50: float
    pred_return_q90: float
    pred_price_q10: float
    pred_price_q50: float
    pred_price_q90: float


class BenchmarkModel(Protocol):
    """Interfaz común de modelos evaluables en el torneo retrospectivo."""

    model_id: str
    model_version: str
    display_name: str

    def predict(
        self,
        *,
        reference_price_clp: float,
        past_matured_returns: np.ndarray,
    ) -> BenchmarkForecast:
        """Emite cuantiles (0.10, 0.50, 0.90) a partir de retornos ya madurados."""
        ...


def enforce_monotonic_quantiles(q10: float, q50: float, q90: float) -> tuple[float, float, float]:
    """Garantiza ``q10 <= q50 <= q90`` ordenando si existiera cruce numérico."""
    ordered = sorted((float(q10), float(q50), float(q90)))
    return ordered[0], ordered[1], ordered[2]


def _returns_to_forecast(
    *,
    model_id: str,
    model_version: str,
    reference_price_clp: float,
    q10: float,
    q50: float,
    q90: float,
) -> BenchmarkForecast:
    if not math.isfinite(reference_price_clp) or reference_price_clp <= 0:
        msg = f"reference_price_clp debe ser positivo y finito, recibido: {reference_price_clp}"
        raise ValueError(msg)

    nq10, nq50, nq90 = enforce_monotonic_quantiles(q10, q50, q90)
    return BenchmarkForecast(
        model_id=model_id,
        model_version=model_version,
        pred_return_q10=nq10,
        pred_return_q50=nq50,
        pred_return_q90=nq90,
        pred_price_q10=reference_price_clp * math.exp(nq10),
        pred_price_q50=reference_price_clp * math.exp(nq50),
        pred_price_q90=reference_price_clp * math.exp(nq90),
    )


@dataclass(frozen=True)
class NaiveZeroReturnBenchmark:
    """Benchmark 1: nivel sin cambio (retorno 0) + bandas empíricas centradas en 0.

    - Pronóstico puntual: ``P[t+h] = P[t]`` (retorno logarítmico 0).
    - Bandas 0.10 y 0.90: cuantiles empíricos de los retornos madurados en la ventana
      previa desplazados por su mediana para preservar dispersión histórica sin drift.
    """

    rolling_window_obs: int = 252
    model_id: str = "naive_zero_return"
    model_version: str = "1.0.0"
    display_name: str = "Nivel sin cambio (RW + bandas empíricas)"

    def predict(
        self,
        *,
        reference_price_clp: float,
        past_matured_returns: np.ndarray,
    ) -> BenchmarkForecast:
        window = _tail_valid_returns(past_matured_returns, self.rolling_window_obs)
        emp_q10, emp_q50, emp_q90 = np.quantile(window, [0.10, 0.50, 0.90])
        q10 = float(emp_q10 - emp_q50)
        q50 = 0.0
        q90 = float(emp_q90 - emp_q50)
        return _returns_to_forecast(
            model_id=self.model_id,
            model_version=self.model_version,
            reference_price_clp=reference_price_clp,
            q10=q10,
            q50=q50,
            q90=q90,
        )


@dataclass(frozen=True)
class RollingMedianEmpiricalBenchmark:
    """Benchmark 2: mediana móvil y cuantiles empíricos de retornos pasados.

    Usa exclusivamente los últimos ``rolling_window_obs`` retornos madurados antes
    del corte ``t`` para estimar los cuantiles 0.10, 0.50 y 0.90 sin supuestos
    paramétricos.
    """

    rolling_window_obs: int = 252
    model_id: str = "rolling_median_empirical"
    model_version: str = "1.0.0"
    display_name: str = "Mediana móvil + cuantiles empíricos (252 obs.)"

    def predict(
        self,
        *,
        reference_price_clp: float,
        past_matured_returns: np.ndarray,
    ) -> BenchmarkForecast:
        window = _tail_valid_returns(past_matured_returns, self.rolling_window_obs)
        q10, q50, q90 = np.quantile(window, [0.10, 0.50, 0.90])
        return _returns_to_forecast(
            model_id=self.model_id,
            model_version=self.model_version,
            reference_price_clp=reference_price_clp,
            q10=float(q10),
            q50=float(q50),
            q90=float(q90),
        )


def _tail_valid_returns(returns: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        msg = "Se requiere al menos un retorno histórico maduro para emitir pronóstico."
        raise ValueError(msg)
    return valid[-window:] if window > 0 else valid


BENCHMARK_MODELS: tuple[BenchmarkModel, ...] = (
    NaiveZeroReturnBenchmark(),
    RollingMedianEmpiricalBenchmark(),
)
