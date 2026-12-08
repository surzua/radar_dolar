"""Gráficos Plotly para el simulador de escenarios USD/CLP."""

from __future__ import annotations

import plotly.graph_objects as go

from radar_dolar.scenarios import SimulationResult, format_clp, format_signed_clp, format_usd


def build_scenario_comparison_chart(result: SimulationResult) -> go.Figure:
    """Construye gráfico comparativo de valor en CLP por escenario."""
    labels = [row.label for row in result.rows]
    values = [row.value_clp for row in result.rows]
    colors = [
        "#1f77b4" if row.is_reference else ("#d97706" if row.diff_clp > 0 else "#0f766e")
        for row in result.rows
    ]
    bar_text = [
        f"{format_clp(row.value_clp)}<br>({format_signed_clp(row.diff_clp)})" for row in result.rows
    ]
    custom_hover = [
        (
            f"<b>{row.label}</b><br>"
            f"Tasa: {format_clp(row.rate_clp_per_usd, decimals=2)} CLP/USD<br>"
            f"Valor estimado: {format_clp(row.value_clp)} CLP<br>"
            f"Diferencia vs. referencia: {format_signed_clp(row.diff_clp)} CLP "
            f"({row.diff_pct:+.2f}%)"
        )
        for row in result.rows
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=bar_text,
                textposition="outside",
                hovertemplate="%{customdata}<extra></extra>",
                customdata=custom_hover,
            )
        ]
    )

    fig.add_hline(
        y=result.reference_value_clp,
        line_dash="dash",
        line_color="#475569",
        annotation_text=(
            f"Referencia ({format_clp(result.reference_rate_clp, decimals=2)} CLP/USD): "
            f"{format_clp(result.reference_value_clp)}"
        ),
        annotation_position="top left",
    )

    max_val = max(max(values), result.reference_value_clp)
    fig.update_layout(
        title=(
            f"Valor en CLP para {format_usd(result.amount_usd)} por escenario "
            "(ilustrativo, no es pronóstico)"
        ),
        xaxis_title="Escenario",
        yaxis_title="Equivalente en pesos chilenos (CLP)",
        yaxis={"range": [0, max_val * 1.18], "tickprefix": "$", "separatethousands": True},
        margin={"t": 70, "r": 20, "b": 40, "l": 70},
        showlegend=False,
        height=430,
    )
    return fig
