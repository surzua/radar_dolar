"""Simulador determinista de conversión USD a CLP bajo escenarios editables.

Las fórmulas siguen explícitamente la Etapa 0 del roadmap:
- Valor en CLP: ``monto_USD * tasa``
- Diferencia frente a referencia: ``monto_USD * (escenario - referencia)``

Los escenarios son ejercicios ilustrativos y condicionales, no pronósticos ni
cotizaciones ejecutables de compra o venta.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from radar_dolar.config import DEFAULT_SCENARIO_RATES_CLP


@dataclass(frozen=True)
class ScenarioInput:
    """Escenario editable de tipo de cambio CLP/USD."""

    label: str
    rate_clp_per_usd: float

    def __post_init__(self) -> None:
        if not self.label.strip():
            msg = "La etiqueta del escenario no puede estar vacía."
            raise ValueError(msg)
        _validate_positive_finite(self.rate_clp_per_usd, "rate_clp_per_usd")


@dataclass(frozen=True)
class ScenarioRow:
    """Resultado calculado para un escenario individual."""

    label: str
    rate_clp_per_usd: float
    value_clp: float
    diff_clp: float
    diff_pct: float
    is_reference: bool = False


@dataclass(frozen=True)
class SimulationResult:
    """Resultado completo de la simulación USD/CLP."""

    amount_usd: float
    reference_rate_clp: float
    reference_value_clp: float
    rows: tuple[ScenarioRow, ...]

    def to_dataframe(self) -> pd.DataFrame:
        """Convierte los escenarios calculados en un DataFrame estructurado."""
        records = [
            {
                "escenario": row.label,
                "tasa_clp_usd": row.rate_clp_per_usd,
                "valor_clp": row.value_clp,
                "diferencia_clp": row.diff_clp,
                "diferencia_pct": row.diff_pct,
                "es_referencia": row.is_reference,
            }
            for row in self.rows
        ]
        return pd.DataFrame(records)


def _validate_positive_finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{field_name} debe ser un número real positivo."
        raise ValueError(msg)
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        msg = f"{field_name} debe ser finito y mayor que cero, recibido: {value}"
        raise ValueError(msg)
    return numeric


def build_default_scenarios(
    rates: Sequence[float] = DEFAULT_SCENARIO_RATES_CLP,
) -> list[ScenarioInput]:
    """Construye los escenarios ilustrativos iniciales definidos en el roadmap."""
    scenarios: list[ScenarioInput] = []
    for idx, rate in enumerate(rates, start=1):
        numeric = _validate_positive_finite(rate, f"rates[{idx - 1}]")
        scenarios.append(
            ScenarioInput(
                label=f"Escenario {idx} ({format_clp(numeric)} CLP/USD)",
                rate_clp_per_usd=numeric,
            )
        )
    return scenarios


def simulate_usd_clp(
    amount_usd: float,
    reference_rate_clp: float,
    scenarios: Sequence[ScenarioInput | float],
) -> SimulationResult:
    """Calcula valor en CLP y diferencia frente a referencia para cada escenario."""
    amount = _validate_positive_finite(amount_usd, "amount_usd")
    ref_rate = _validate_positive_finite(reference_rate_clp, "reference_rate_clp")

    if not scenarios:
        msg = "Debe proporcionar al menos un escenario."
        raise ValueError(msg)

    normalized: list[ScenarioInput] = []
    for idx, item in enumerate(scenarios, start=1):
        if isinstance(item, ScenarioInput):
            normalized.append(item)
        else:
            numeric = _validate_positive_finite(item, f"scenarios[{idx - 1}]")
            normalized.append(
                ScenarioInput(
                    label=f"Escenario {idx} ({format_clp(numeric)} CLP/USD)",
                    rate_clp_per_usd=numeric,
                )
            )

    ref_value = amount * ref_rate
    rows: list[ScenarioRow] = []
    for scenario in normalized:
        value_clp = amount * scenario.rate_clp_per_usd
        diff_clp = amount * (scenario.rate_clp_per_usd - ref_rate)
        diff_pct = ((scenario.rate_clp_per_usd - ref_rate) / ref_rate) * 100.0
        rows.append(
            ScenarioRow(
                label=scenario.label,
                rate_clp_per_usd=scenario.rate_clp_per_usd,
                value_clp=value_clp,
                diff_clp=diff_clp,
                diff_pct=diff_pct,
                is_reference=math.isclose(scenario.rate_clp_per_usd, ref_rate, rel_tol=1e-9),
            )
        )

    return SimulationResult(
        amount_usd=amount,
        reference_rate_clp=ref_rate,
        reference_value_clp=ref_value,
        rows=tuple(rows),
    )


def format_clp(value: float, decimals: int = 0) -> str:
    """Formatea pesos chilenos con separador de miles '.' y decimal ','."""
    formatted = f"{value:,.{decimals}f}"
    chilean = formatted.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"${chilean}"


def format_signed_clp(value: float, decimals: int = 0) -> str:
    """Formatea una diferencia en CLP incluyendo signo explícito."""
    if math.isclose(value, 0.0, abs_tol=10 ** (-(decimals + 2))):
        return format_clp(0.0, decimals=decimals)
    sign = "+" if value > 0 else "-"
    return f"{sign}{format_clp(abs(value), decimals=decimals)}"


def format_usd(value: float, decimals: int = 2) -> str:
    """Formatea un monto en USD con separador de miles '.' y decimal ','."""
    formatted = f"{value:,.{decimals}f}"
    chilean = formatted.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"USD {chilean}"
