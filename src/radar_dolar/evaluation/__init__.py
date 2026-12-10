"""Evaluación temporal con embargo, métricas de error, calibración y backtest ML."""

from radar_dolar.evaluation.ablation import (
    DEFAULT_ABLATION_CONFIG_PATH,
    RETROSPECTIVE_KNOWLEDGE_WARNING,
    AblationConfig,
    AblationResult,
    load_ablation_config,
    moving_block_bootstrap_diff_ci,
    run_ablation_experiment,
)
from radar_dolar.evaluation.backtest import (
    TournamentConfig,
    TournamentResult,
    load_tournament_config,
    run_benchmark_backtest,
)
from radar_dolar.evaluation.calibration import (
    compute_binary_classification_metrics,
    compute_brier_score,
    compute_calibration_curve_frame,
    compute_distribution_calibration_frame,
    compute_ece,
)
from radar_dolar.evaluation.metrics import (
    compute_metrics_frame,
    compute_metrics_row,
    pinball_loss,
)
from radar_dolar.evaluation.probabilistic_backtest import (
    DEFAULT_FORECAST_CONFIG_PATH,
    PRIMARY_BENCHMARK_ID,
    ForecastConfig,
    ProbabilisticBacktestResult,
    load_forecast_config,
    run_probabilistic_backtest,
)

__all__ = [
    "AblationConfig",
    "AblationResult",
    "DEFAULT_ABLATION_CONFIG_PATH",
    "DEFAULT_FORECAST_CONFIG_PATH",
    "PRIMARY_BENCHMARK_ID",
    "RETROSPECTIVE_KNOWLEDGE_WARNING",
    "ForecastConfig",
    "ProbabilisticBacktestResult",
    "TournamentConfig",
    "TournamentResult",
    "compute_binary_classification_metrics",
    "compute_brier_score",
    "compute_calibration_curve_frame",
    "compute_distribution_calibration_frame",
    "compute_ece",
    "compute_metrics_frame",
    "compute_metrics_row",
    "load_ablation_config",
    "load_forecast_config",
    "load_tournament_config",
    "moving_block_bootstrap_diff_ci",
    "pinball_loss",
    "run_ablation_experiment",
    "run_benchmark_backtest",
    "run_probabilistic_backtest",
]
