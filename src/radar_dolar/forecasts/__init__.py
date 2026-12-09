"""Modelos de pronóstico de referencia (benchmarks), ML cuantílico, volatilidad y alertas."""

from radar_dolar.forecasts.benchmarks import (
    BENCHMARK_MODELS,
    BenchmarkForecast,
    BenchmarkModel,
    NaiveZeroReturnBenchmark,
    RollingMedianEmpiricalBenchmark,
    enforce_monotonic_quantiles,
)
from radar_dolar.forecasts.quantile_lgbm import (
    QUANTILE_LEVELS,
    LightGBMQuantileConfig,
    LightGBMQuantileModel,
    detect_and_correct_quantile_crossing,
)
from radar_dolar.forecasts.shock_classifier import (
    EmpiricalShockRateBaseline,
    LightGBMShockClassifier,
    LogisticShockClassifier,
    ShockClassifierConfig,
    select_alert_threshold_on_dev,
)
from radar_dolar.forecasts.volatility import (
    GarchParameters,
    GarchVolatilityModel,
    ProbabilisticForecast,
    StudentTDistribution,
    fit_garch11_parameters,
)

__all__ = [
    "BENCHMARK_MODELS",
    "BenchmarkForecast",
    "BenchmarkModel",
    "EmpiricalShockRateBaseline",
    "GarchParameters",
    "GarchVolatilityModel",
    "LightGBMQuantileConfig",
    "LightGBMQuantileModel",
    "LightGBMShockClassifier",
    "LogisticShockClassifier",
    "NaiveZeroReturnBenchmark",
    "ProbabilisticForecast",
    "QUANTILE_LEVELS",
    "RollingMedianEmpiricalBenchmark",
    "ShockClassifierConfig",
    "StudentTDistribution",
    "detect_and_correct_quantile_crossing",
    "enforce_monotonic_quantiles",
    "fit_garch11_parameters",
    "select_alert_threshold_on_dev",
]
