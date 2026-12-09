"""Modelo estadístico de volatilidad condicional GARCH(1,1) con distribución Student-t.

Cumple dos roles en Etapa 3 (sección 7 del roadmap):
1. Referencia estadística transparente de volatilidad condicional frente a benchmarks
   empíricos y LightGBM cuantílico.
2. Distribución predictiva explícita (Student-t escalada por la volatilidad proyectada
   a horizonte ``h``) capaz de responder probabilidades de superar cualquier umbral
   arbitrario en CLP/USD, cosa que tres cuantiles aislados no definen por sí solos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from radar_dolar.forecasts.benchmarks import enforce_monotonic_quantiles


@dataclass(frozen=True)
class GarchParameters:
    """Parámetros estimados de GARCH(1,1) y grados de libertad Student-t."""

    omega: float
    alpha: float
    beta: float
    df: float
    long_run_var: float
    fit_method: str


@dataclass(frozen=True)
class StudentTDistribution:
    """Distribución predictiva explícita en retorno logarítmico ``r_{t, h}``."""

    df: float
    loc: float
    scale: float
    horizon_obs: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.df) or self.df <= 2.0:
            msg = f"df debe ser > 2 para varianza finita, recibido: {self.df}"
            raise ValueError(msg)
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            msg = f"scale debe ser positivo y finito, recibido: {self.scale}"
            raise ValueError(msg)

    def quantile(self, tau: float) -> float:
        """Retorna el cuantil ``tau`` en retorno logarítmico."""
        if not 0.0 < tau < 1.0:
            msg = f"tau debe estar en (0, 1), recibido: {tau}"
            raise ValueError(msg)
        return float(stats.t.ppf(tau, df=self.df, loc=self.loc, scale=self.scale))

    def cdf(self, log_return: float) -> float:
        """Probabilidad acumulada P(r_{t,h} <= log_return)."""
        return float(stats.t.cdf(log_return, df=self.df, loc=self.loc, scale=self.scale))

    def prob_exceed_price(
        self,
        threshold_price_clp: float,
        reference_price_clp: float,
    ) -> float:
        """Probabilidad estimada P(P[t+h] > threshold_price_clp)."""
        if threshold_price_clp <= 0 or reference_price_clp <= 0:
            msg = "Los precios deben ser estrictamente positivos."
            raise ValueError(msg)
        log_threshold = math.log(threshold_price_clp / reference_price_clp)
        return float(stats.t.sf(log_threshold, df=self.df, loc=self.loc, scale=self.scale))

    def prob_below_price(
        self,
        threshold_price_clp: float,
        reference_price_clp: float,
    ) -> float:
        """Probabilidad estimada P(P[t+h] < threshold_price_clp)."""
        return 1.0 - self.prob_exceed_price(threshold_price_clp, reference_price_clp)

    def prob_abs_return_exceed(self, threshold_return: float) -> float:
        """Probabilidad estimada P(|r_{t,h}| > threshold_return)."""
        if threshold_return < 0:
            msg = f"threshold_return debe ser >= 0, recibido: {threshold_return}"
            raise ValueError(msg)
        upper_tail = float(stats.t.sf(threshold_return, df=self.df, loc=self.loc, scale=self.scale))
        lower_tail = float(
            stats.t.cdf(-threshold_return, df=self.df, loc=self.loc, scale=self.scale)
        )
        return float(np.clip(upper_tail + lower_tail, 0.0, 1.0))


@dataclass(frozen=True)
class ProbabilisticForecast:
    """Pronóstico probabilístico extendido con metadatos de cruce y distribución."""

    model_id: str
    model_version: str
    pred_return_q10: float
    pred_return_q50: float
    pred_return_q90: float
    pred_price_q10: float
    pred_price_q50: float
    pred_price_q90: float
    crossing_detected: bool = False
    dist_family: str | None = None
    dist_df: float = float("nan")
    dist_loc: float = float("nan")
    dist_scale: float = float("nan")


def _filter_garch_variances(
    r2: np.ndarray,
    *,
    omega: float,
    alpha: float,
    beta: float,
    init_var: float,
) -> np.ndarray:
    """Ejecuta la recursión causal sigma^2_t = omega + alpha*r^2_{t-1} + beta*sigma^2_{t-1}."""
    n = r2.size
    variances = np.empty(n, dtype=float)
    prev_var = max(init_var, 1e-10)
    variances[0] = prev_var
    for idx in range(1, n):
        next_var = omega + alpha * r2[idx - 1] + beta * prev_var
        prev_var = next_var if next_var > 1e-12 else 1e-12
        variances[idx] = prev_var
    return variances


def _estimate_student_t_df(standardized_residuals: np.ndarray) -> float:
    """Estima grados de libertad Student-t (varianza unitaria) por máxima verosimilitud 1D."""
    z = standardized_residuals[np.isfinite(standardized_residuals)]
    if z.size < 30:
        return 8.0

    def neg_log_lik(nu: float) -> float:
        scale = math.sqrt((nu - 2.0) / nu)
        ll = stats.t.logpdf(z, df=nu, loc=0.0, scale=scale)
        total = float(np.sum(ll))
        return -total if math.isfinite(total) else 1e12

    res = optimize.minimize_scalar(
        neg_log_lik,
        bounds=(4.5, 40.0),
        method="bounded",
        options={"xatol": 1e-2, "maxiter": 40},
    )
    if res.success and math.isfinite(float(res.x)):
        return float(np.clip(res.x, 4.5, 40.0))
    return 8.0


def fit_garch11_parameters(daily_log_returns: np.ndarray) -> GarchParameters:
    """Ajusta GARCH(1,1) por QMLE gaussiana + grados de libertad Student-t.

    Si la serie es demasiado corta, constante o el optimizador no converge bajo
    estacionariedad (alpha + beta < 0.995), degrada de forma controlada a EWMA
    (RiskMetrics alpha=0.06, beta=0.94).
    """
    arr = np.asarray(daily_log_returns, dtype=float)
    valid = arr[np.isfinite(arr)]
    if valid.size < 40:
        sample_var = float(np.var(valid, ddof=1)) if valid.size >= 2 else 1e-5
        sample_var = max(sample_var, 1e-8)
        return GarchParameters(
            omega=0.0,
            alpha=0.06,
            beta=0.94,
            df=8.0,
            long_run_var=sample_var,
            fit_method="ewma_fallback",
        )

    # Escalamos retornos a porcentaje (*100) para estabilidad numérica en L-BFGS-B.
    scaled = valid * 100.0
    r2 = scaled * scaled
    sample_var_scaled = max(float(np.var(scaled, ddof=1)), 1e-6)

    def neg_qmle(params: np.ndarray) -> float:
        omega_s, alpha, beta = float(params[0]), float(params[1]), float(params[2])
        if omega_s <= 1e-8 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.995:
            return 1e12
        var_s = _filter_garch_variances(
            r2,
            omega=omega_s,
            alpha=alpha,
            beta=beta,
            init_var=sample_var_scaled,
        )
        ll = 0.5 * np.sum(np.log(var_s) + (r2 / var_s))
        return float(ll) if math.isfinite(float(ll)) else 1e12

    init = np.array([sample_var_scaled * 0.05, 0.07, 0.88], dtype=float)
    bounds = [(1e-7, sample_var_scaled * 5.0), (1e-4, 0.35), (0.40, 0.985)]

    result = optimize.minimize(
        neg_qmle,
        x0=init,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 80, "ftol": 1e-7},
    )

    if result.success:
        omega_s, alpha, beta = (float(result.x[0]), float(result.x[1]), float(result.x[2]))
        if omega_s > 0.0 and (alpha + beta) < 0.995:
            omega = omega_s / 10_000.0
            long_run_var = max(omega / (1.0 - alpha - beta), 1e-10)
            var_s = _filter_garch_variances(
                r2,
                omega=omega_s,
                alpha=alpha,
                beta=beta,
                init_var=sample_var_scaled,
            )
            std_resid = scaled / np.sqrt(var_s)
            df = _estimate_student_t_df(std_resid)
            return GarchParameters(
                omega=omega,
                alpha=alpha,
                beta=beta,
                df=df,
                long_run_var=long_run_var,
                fit_method="garch11_mle",
            )

    # Fallback determinista EWMA
    sample_var = sample_var_scaled / 10_000.0
    var_ewma = _filter_garch_variances(
        valid * valid,
        omega=0.0,
        alpha=0.06,
        beta=0.94,
        init_var=sample_var,
    )
    std_resid = valid / np.sqrt(var_ewma)
    df = _estimate_student_t_df(std_resid)
    return GarchParameters(
        omega=0.0,
        alpha=0.06,
        beta=0.94,
        df=df,
        long_run_var=sample_var,
        fit_method="ewma_fallback",
    )


class GarchVolatilityModel:
    """Modelo probabilístico GARCH(1,1)-t con proyección multi-horizonte y CDF explícita."""

    model_id: str = "garch_t_volatility"
    model_version: str = "1.0.0"
    display_name: str = "GARCH(1,1)-t (volatilidad condicional)"

    def __init__(self, *, max_fit_window_obs: int = 1260) -> None:
        self.max_fit_window_obs = max_fit_window_obs
        self.params_: GarchParameters | None = None

    def fit(self, daily_log_returns: np.ndarray) -> GarchVolatilityModel:
        """Ajusta parámetros GARCH(1,1)-t usando exclusivamente retornos diarios pasados."""
        arr = np.asarray(daily_log_returns, dtype=float)
        valid = arr[np.isfinite(arr)]
        if self.max_fit_window_obs > 0 and valid.size > self.max_fit_window_obs:
            valid = valid[-self.max_fit_window_obs :]
        self.params_ = fit_garch11_parameters(valid)
        return self

    def next_step_variance(self, daily_log_returns_up_to_t: np.ndarray) -> float:
        """Filtra la varianza condicional a 1 paso sigma^2_{t+1|t} con datos hasta t."""
        if self.params_ is None:
            msg = "Debe llamar a fit() antes de proyectar volatilidad."
            raise RuntimeError(msg)
        p = self.params_
        arr = np.asarray(daily_log_returns_up_to_t, dtype=float)
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            return max(p.long_run_var, 1e-10)

        window = valid[-min(valid.size, max(self.max_fit_window_obs, 252)) :]
        r2 = window * window
        filtered = _filter_garch_variances(
            r2,
            omega=p.omega,
            alpha=p.alpha,
            beta=p.beta,
            init_var=p.long_run_var,
        )
        next_var = p.omega + p.alpha * float(r2[-1]) + p.beta * float(filtered[-1])
        return max(next_var, 1e-10)

    def predict_distribution_from_variance(
        self,
        *,
        sigma2_1: float,
        horizon_obs: int,
    ) -> StudentTDistribution:
        """Proyecta la distribución Student-t acumulada dada la varianza a 1 paso."""
        if self.params_ is None:
            msg = "Debe llamar a fit() antes de proyectar la distribución."
            raise RuntimeError(msg)
        if horizon_obs <= 0:
            msg = f"horizon_obs debe ser positivo, recibido: {horizon_obs}"
            raise ValueError(msg)

        p = self.params_
        persistence = p.alpha + p.beta

        if p.fit_method == "garch11_mle" and persistence < 0.999:
            # Suma geométrica cerrada equivalente al loop paso a paso
            if horizon_obs == 1:
                total_var = max(sigma2_1, 1e-10)
            else:
                geom_sum = (1.0 - persistence**horizon_obs) / (1.0 - persistence)
                total_var = horizon_obs * p.long_run_var + geom_sum * (sigma2_1 - p.long_run_var)
                total_var = max(total_var, 1e-10)
        else:
            # Bajo EWMA (IGARCH), la varianza proyectada crece linealmente con h.
            total_var = float(horizon_obs) * max(sigma2_1, 1e-10)

        # Escala de Student-t tal que Var(T) = scale^2 * df / (df - 2) == total_var.
        scale = math.sqrt(max(total_var, 1e-10) * (p.df - 2.0) / p.df)
        return StudentTDistribution(
            df=p.df,
            loc=0.0,
            scale=scale,
            horizon_obs=horizon_obs,
        )

    def predict_distribution(
        self,
        *,
        daily_log_returns_up_to_t: np.ndarray,
        horizon_obs: int,
    ) -> StudentTDistribution:
        """Proyecta la distribución Student-t acumulada para el horizonte ``horizon_obs``."""
        sigma2_1 = self.next_step_variance(daily_log_returns_up_to_t)
        return self.predict_distribution_from_variance(
            sigma2_1=sigma2_1,
            horizon_obs=horizon_obs,
        )

    def predict_from_variance(
        self,
        *,
        reference_price_clp: float,
        sigma2_1: float,
        horizon_obs: int,
    ) -> ProbabilisticForecast:
        """Emite cuantiles (0.10, 0.50, 0.90) y distribución Student-t desde sigma2_1."""
        if not math.isfinite(reference_price_clp) or reference_price_clp <= 0:
            msg = f"reference_price_clp debe ser positivo y finito, recibido: {reference_price_clp}"
            raise ValueError(msg)

        dist = self.predict_distribution_from_variance(
            sigma2_1=sigma2_1,
            horizon_obs=horizon_obs,
        )
        raw_q10 = dist.quantile(0.10)
        raw_q50 = dist.quantile(0.50)
        raw_q90 = dist.quantile(0.90)
        crossing = (raw_q10 > raw_q50) or (raw_q50 > raw_q90)
        nq10, nq50, nq90 = enforce_monotonic_quantiles(raw_q10, raw_q50, raw_q90)

        return ProbabilisticForecast(
            model_id=self.model_id,
            model_version=self.model_version,
            pred_return_q10=nq10,
            pred_return_q50=nq50,
            pred_return_q90=nq90,
            pred_price_q10=reference_price_clp * math.exp(nq10),
            pred_price_q50=reference_price_clp * math.exp(nq50),
            pred_price_q90=reference_price_clp * math.exp(nq90),
            crossing_detected=crossing,
            dist_family="student_t",
            dist_df=dist.df,
            dist_loc=dist.loc,
            dist_scale=dist.scale,
        )

    def predict(
        self,
        *,
        reference_price_clp: float,
        daily_log_returns_up_to_t: np.ndarray,
        horizon_obs: int,
    ) -> ProbabilisticForecast:
        """Emite cuantiles (0.10, 0.50, 0.90) y parámetros de distribución Student-t."""
        sigma2_1 = self.next_step_variance(daily_log_returns_up_to_t)
        return self.predict_from_variance(
            reference_price_clp=reference_price_clp,
            sigma2_1=sigma2_1,
            horizon_obs=horizon_obs,
        )
