"""Gráficos Plotly para el simulador de escenarios y el radar histórico USD/CLP."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from radar_dolar.features import HistorySummary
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


def build_history_line_chart(
    summary: HistorySummary,
    *,
    highlight_episodes: bool = True,
) -> go.Figure:
    """Construye gráfico interactivo de la serie histórica USD/CLP con episodios."""
    df = summary.window_df
    hover_text = [
        (
            f"<b>{row.observation_date.strftime('%d-%m-%Y')}</b><br>"
            f"Dólar observado: {format_clp(row.value, decimals=2)} CLP/USD<br>"
            + (
                f"Variación diaria: {format_signed_clp(row.daily_diff_clp, decimals=2)} "
                f"({row.daily_pct_change:+.2f}%)"
                if pd.notna(row.daily_pct_change)
                else "Variación diaria: n/d (inicio de serie)"
            )
        )
        for row in df.itertuples(index=False)
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["observation_date"],
            y=df["value"],
            mode="lines",
            name="Dólar observado (BCCh)",
            line={"color": "#1d4ed8", "width": 2},
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover_text,
        )
    )

    if highlight_episodes and not summary.top_episodes_df.empty:
        episodes = summary.top_episodes_df
        ep_colors = [
            "#dc2626" if val > 0 else "#0f766e" for val in episodes["daily_pct_change"].tolist()
        ]
        ep_hover = [
            (
                f"<b>Episodio destacado — {row.observation_date.strftime('%d-%m-%Y')}</b><br>"
                f"Dólar observado: {format_clp(row.value, decimals=2)} CLP/USD<br>"
                f"Variación diaria: {format_signed_clp(row.daily_diff_clp, decimals=2)} "
                f"({row.daily_pct_change:+.2f}%)"
            )
            for row in episodes.itertuples(index=False)
        ]
        fig.add_trace(
            go.Scatter(
                x=episodes["observation_date"],
                y=episodes["value"],
                mode="markers",
                name=f"Top {len(episodes)} movimientos diarios",
                marker={"size": 9, "color": ep_colors, "line": {"color": "#ffffff", "width": 1.5}},
                hovertemplate="%{customdata}<extra></extra>",
                customdata=ep_hover,
            )
        )

    fig.update_layout(
        title=(
            f"Dólar observado BCCh ({summary.first_date.strftime('%d-%m-%Y')} "
            f"a {summary.last_date.strftime('%d-%m-%Y')})"
        ),
        xaxis_title="Fecha de observación (solo días hábiles publicados)",
        yaxis_title="CLP por USD",
        yaxis={"tickprefix": "$", "separatethousands": True},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 75, "r": 20, "b": 45, "l": 70},
        height=440,
    )
    return fig


def build_daily_returns_chart(summary: HistorySummary) -> go.Figure:
    """Construye gráfico de barras con la variación porcentual diaria del periodo."""
    df = summary.window_df.dropna(subset=["daily_pct_change"])
    colors = ["#dc2626" if val > 0 else "#0f766e" for val in df["daily_pct_change"].tolist()]
    hover_text = [
        (
            f"<b>{row.observation_date.strftime('%d-%m-%Y')}</b><br>"
            f"Variación diaria: {row.daily_pct_change:+.2f}% "
            f"({format_signed_clp(row.daily_diff_clp, decimals=2)} CLP)<br>"
            f"Nivel: {format_clp(row.value, decimals=2)} CLP/USD"
        )
        for row in df.itertuples(index=False)
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=df["observation_date"],
                y=df["daily_pct_change"],
                marker_color=colors,
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover_text,
            )
        ]
    )
    fig.add_hline(y=0.0, line_color="#475569", line_width=1)
    fig.update_layout(
        title="Variación porcentual diaria entre observaciones consecutivas (%)",
        xaxis_title="Fecha de observación",
        yaxis_title="Cambio diario (%)",
        yaxis={"ticksuffix": "%"},
        margin={"t": 55, "r": 20, "b": 40, "l": 65},
        showlegend=False,
        height=300,
    )
    return fig
