"""Pruebas unitarias para el simulador condicional USD/CLP."""

from __future__ import annotations

import math

import pytest

from radar_dolar.scenarios import (
    ScenarioInput,
    build_default_scenarios,
    format_clp,
    format_signed_clp,
    format_usd,
    simulate_usd_clp,
)


def test_roadmap_worked_example_usd_1000() -> None:
    """Verifica el ejemplo explícito de la Etapa 0 en el roadmap."""
    scenarios = build_default_scenarios()
    result = simulate_usd_clp(
        amount_usd=1000.0,
        reference_rate_clp=1000.0,
        scenarios=scenarios,
    )

    assert result.amount_usd == 1000.0
    assert result.reference_value_clp == 1_000_000.0
    assert [row.value_clp for row in result.rows] == [1_000_000.0, 1_025_000.0, 1_050_000.0]
    assert [row.diff_clp for row in result.rows] == [0.0, 25_000.0, 50_000.0]
    assert [pytest.approx(row.diff_pct) for row in result.rows] == [0.0, 2.5, 5.0]
    assert result.rows[0].is_reference is True
    assert result.rows[1].is_reference is False


def test_simulate_with_external_reference_and_negative_diff() -> None:
    result = simulate_usd_clp(
        amount_usd=500.0,
        reference_rate_clp=980.0,
        scenarios=[
            ScenarioInput(label="Baja", rate_clp_per_usd=950.0),
            ScenarioInput(label="Alza", rate_clp_per_usd=1020.0),
        ],
    )

    assert result.reference_value_clp == 490_000.0
    assert result.rows[0].value_clp == 475_000.0
    assert result.rows[0].diff_clp == -15_000.0
    assert result.rows[1].value_clp == 510_000.0
    assert result.rows[1].diff_clp == 20_000.0


def test_simulate_accepts_raw_float_rates_and_exports_dataframe() -> None:
    result = simulate_usd_clp(amount_usd=100.0, reference_rate_clp=950.0, scenarios=[900.0, 1000.0])
    df = result.to_dataframe()

    assert list(df.columns) == [
        "escenario",
        "tasa_clp_usd",
        "valor_clp",
        "diferencia_clp",
        "diferencia_pct",
        "es_referencia",
    ]
    assert len(df) == 2
    assert df["valor_clp"].tolist() == [90_000.0, 100_000.0]


@pytest.mark.parametrize("bad_amount", [0.0, -10.0, math.nan, math.inf, True])
def test_simulate_rejects_invalid_amount(bad_amount: float) -> None:
    with pytest.raises(ValueError, match="amount_usd"):
        simulate_usd_clp(amount_usd=bad_amount, reference_rate_clp=1000.0, scenarios=[1000.0])


def test_simulate_rejects_empty_scenarios_and_blank_label() -> None:
    with pytest.raises(ValueError, match="al menos un escenario"):
        simulate_usd_clp(amount_usd=100.0, reference_rate_clp=1000.0, scenarios=[])

    with pytest.raises(ValueError, match="etiqueta"):
        ScenarioInput(label="   ", rate_clp_per_usd=1000.0)


def test_chilean_currency_formatters() -> None:
    assert format_clp(1_025_000.0) == "$1.025.000"
    assert format_clp(985.45, decimals=2) == "$985,45"
    assert format_signed_clp(25_000.0) == "+$25.000"
    assert format_signed_clp(-15_000.0) == "-$15.000"
    assert format_signed_clp(0.0) == "$0"
    assert format_usd(1250.5) == "USD 1.250,50"
