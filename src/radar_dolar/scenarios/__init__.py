"""Módulo de simulación condicional de escenarios USD/CLP."""

from radar_dolar.scenarios.simulator import (
    ScenarioInput,
    ScenarioRow,
    SimulationResult,
    build_default_scenarios,
    format_clp,
    format_signed_clp,
    format_usd,
    simulate_usd_clp,
)

__all__ = [
    "ScenarioInput",
    "ScenarioRow",
    "SimulationResult",
    "build_default_scenarios",
    "format_clp",
    "format_signed_clp",
    "format_usd",
    "simulate_usd_clp",
]
