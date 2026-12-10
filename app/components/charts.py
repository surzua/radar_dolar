"""Gráficos Plotly para el simulador de escenarios y el radar histórico USD/CLP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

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


def build_tournament_backtest_chart(
    subset_df: pd.DataFrame,
    *,
    model_name: str,
    horizon_obs: int,
    split_label: str,
) -> go.Figure:
    """Grafica bandas [q10, q90], pronóstico puntual q50 y valor real en target_date."""
    df = subset_df.sort_values("target_date", ascending=True)
    hover_actual = [
        (
            f"<b>Objetivo: {row.target_date.strftime('%d-%m-%Y')}</b> "
            f"(corte {row.cutoff_date.strftime('%d-%m-%Y')})<br>"
            f"Observado: {format_clp(row.actual_price_clp, decimals=2)} CLP/USD<br>"
            f"Pronóstico q50: {format_clp(row.pred_price_q50, decimals=2)} CLP/USD<br>"
            f"Banda 80% [q10, q90]: [{format_clp(row.pred_price_q10, decimals=2)}, "
            f"{format_clp(row.pred_price_q90, decimals=2)}]<br>"
            f"Error (real − q50): "
            f"{format_signed_clp(row.actual_price_clp - row.pred_price_q50, decimals=2)}"
        )
        for row in df.itertuples(index=False)
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["target_date"],
            y=df["pred_price_q90"],
            mode="lines",
            line={"width": 0},
            name="Cuantil 0,90",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["target_date"],
            y=df["pred_price_q10"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.16)",
            name="Banda 80% [q10, q90]",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["target_date"],
            y=df["pred_price_q50"],
            mode="lines",
            name="Pronóstico q50",
            line={"color": "#2563eb", "width": 1.6, "dash": "dash"},
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["target_date"],
            y=df["actual_price_clp"],
            mode="lines",
            name="Observado BCCh",
            line={"color": "#0f172a", "width": 2.0},
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover_actual,
        )
    )

    fig.update_layout(
        title=(
            f"Pronóstico retrospectivo vs. observado — {model_name} "
            f"(h = {horizon_obs} obs., {split_label})"
        ),
        xaxis_title="Fecha objetivo (cuando madura el pronóstico)",
        yaxis_title="CLP por USD",
        yaxis={"tickprefix": "$", "separatethousands": True},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 75, "r": 20, "b": 45, "l": 70},
        height=440,
    )
    return fig


def build_subperiod_mae_chart(
    by_year_df: pd.DataFrame,
    *,
    horizon_obs: int,
) -> go.Figure:
    """Compara MAE en CLP por año calendario y modelo para evaluar cambios de régimen."""
    fig = go.Figure()
    palette = ["#1d4ed8", "#d97706", "#0f766e", "#7c3aed"]
    for idx, (model_name, group) in enumerate(by_year_df.groupby("model_name", sort=True)):
        ordered = group.sort_values("cutoff_year")
        fig.add_trace(
            go.Bar(
                x=ordered["cutoff_year"].astype(str),
                y=ordered["mae_clp"],
                name=str(model_name),
                marker_color=palette[idx % len(palette)],
                hovertemplate=(
                    f"<b>{model_name}</b><br>"
                    "Año de corte: %{x}<br>"
                    "MAE: $%{y:,.2f} CLP<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=f"MAE en CLP por año de corte (h = {horizon_obs} obs.)",
        xaxis_title="Año calendario del corte",
        yaxis_title="MAE (CLP)",
        yaxis={"tickprefix": "$", "separatethousands": True},
        barmode="group",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 70, "r": 20, "b": 40, "l": 65},
        height=340,
    )
    return fig


def build_subperiod_coverage_chart(
    by_year_df: pd.DataFrame,
    *,
    horizon_obs: int,
) -> go.Figure:
    """Muestra cobertura empírica del intervalo [q10, q90] por año frente al objetivo 80%."""
    fig = go.Figure()
    palette = ["#1d4ed8", "#d97706", "#0f766e", "#7c3aed"]
    for idx, (model_name, group) in enumerate(by_year_df.groupby("model_name", sort=True)):
        ordered = group.sort_values("cutoff_year")
        fig.add_trace(
            go.Scatter(
                x=ordered["cutoff_year"].astype(str),
                y=ordered["coverage_80_pct"],
                mode="lines+markers",
                name=str(model_name),
                line={"color": palette[idx % len(palette)], "width": 2},
                hovertemplate=(
                    f"<b>{model_name}</b><br>"
                    "Año de corte: %{x}<br>"
                    "Cobertura: %{y:.1f}%<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=80.0,
        line_dash="dash",
        line_color="#475569",
        annotation_text="Objetivo nominal (80%)",
        annotation_position="top left",
    )
    fig.update_layout(
        title=f"Cobertura empírica de la banda [q10, q90] por año (h = {horizon_obs} obs.)",
        xaxis_title="Año calendario del corte",
        yaxis_title="Cobertura (%)",
        yaxis={"range": [0, 105], "ticksuffix": "%"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 70, "r": 20, "b": 40, "l": 65},
        height=340,
    )
    return fig


def build_latest_fan_chart(
    model_latest_df: pd.DataFrame,
    *,
    model_name: str,
    cutoff_date_str: str,
    reference_price_clp: float,
    benchmark_latest_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Construye gráfico de abanico multi-horizonte [q10, q50, q90] desde el último corte."""
    ordered = model_latest_df.sort_values("horizon_obs", ascending=True)
    x_labels = ["Hoy (t=0)"] + [f"+{int(h)} obs." for h in ordered["horizon_obs"].tolist()]
    y_q10 = [reference_price_clp] + ordered["pred_price_q10"].astype(float).tolist()
    y_q50 = [reference_price_clp] + ordered["pred_price_q50"].astype(float).tolist()
    y_q90 = [reference_price_clp] + ordered["pred_price_q90"].astype(float).tolist()

    hover_q50 = [
        f"<b>{lbl}</b><br>"
        f"Mediana q50: {format_clp(med, decimals=2)} CLP/USD<br>"
        f"Banda 80% [q10, q90]: [{format_clp(lo, decimals=2)}, {format_clp(hi, decimals=2)}]"
        for lbl, lo, med, hi in zip(x_labels, y_q10, y_q50, y_q90, strict=True)
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=y_q90,
            mode="lines",
            line={"width": 0},
            name="Cuantil 0,90",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=y_q10,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.20)",
            name=f"Banda 80% — {model_name}",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=y_q50,
            mode="lines+markers",
            name=f"Mediana q50 — {model_name}",
            line={"color": "#1d4ed8", "width": 2.5},
            marker={"size": 8},
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover_q50,
        )
    )

    if benchmark_latest_df is not None and not benchmark_latest_df.empty:
        bench_ord = benchmark_latest_df.sort_values("horizon_obs", ascending=True)
        bx = ["Hoy (t=0)"] + [f"+{int(h)} obs." for h in bench_ord["horizon_obs"].tolist()]
        b_q90 = [reference_price_clp] + bench_ord["pred_price_q90"].astype(float).tolist()
        b_q10 = [reference_price_clp] + bench_ord["pred_price_q10"].astype(float).tolist()
        fig.add_trace(
            go.Scatter(
                x=bx,
                y=b_q90,
                mode="lines",
                name="Banda 80% benchmark RW",
                line={"color": "#64748b", "width": 1.4, "dash": "dot"},
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bx,
                y=b_q10,
                mode="lines",
                showlegend=False,
                line={"color": "#64748b", "width": 1.4, "dash": "dot"},
                hoverinfo="skip",
            )
        )

    fig.add_hline(
        y=reference_price_clp,
        line_dash="dash",
        line_color="#94a3b8",
        line_width=1,
    )
    fig.update_layout(
        title=(
            f"Abanico probabilístico emitido el {cutoff_date_str} "
            f"(referencia {format_clp(reference_price_clp, decimals=2)} CLP/USD)"
        ),
        xaxis_title="Horizonte (observaciones hábiles de la serie BCCh)",
        yaxis_title="CLP por USD",
        yaxis={"tickprefix": "$", "separatethousands": True},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 75, "r": 20, "b": 45, "l": 70},
        height=400,
    )
    return fig


def build_threshold_distribution_chart(
    *,
    dist_df_val: float,
    dist_loc: float,
    dist_scale: float,
    reference_price_clp: float,
    threshold_price_clp: float,
    horizon_obs: int,
    prob_exceed: float,
) -> go.Figure:
    """Grafica la densidad explícita Student-t en CLP/USD y sombrea P(P[t+h] > umbral)."""
    r_min = float(stats.t.ppf(0.005, df=dist_df_val, loc=dist_loc, scale=dist_scale))
    r_max = float(stats.t.ppf(0.995, df=dist_df_val, loc=dist_loc, scale=dist_scale))
    r_grid = np.linspace(r_min, r_max, 240)
    price_grid = reference_price_clp * np.exp(r_grid)
    # Cambio de variable: f_P(p) = f_R(log(p/P0)) / p
    pdf_price = stats.t.pdf(r_grid, df=dist_df_val, loc=dist_loc, scale=dist_scale) / price_grid

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=price_grid,
            y=pdf_price,
            mode="lines",
            name="Densidad predictiva GARCH-t",
            line={"color": "#1d4ed8", "width": 2.2},
            hovertemplate="Nivel: $%{x:,.2f} CLP/USD<extra></extra>",
        )
    )

    tail_mask = price_grid >= threshold_price_clp
    if np.any(tail_mask):
        fig.add_trace(
            go.Scatter(
                x=price_grid[tail_mask],
                y=pdf_price[tail_mask],
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(220, 38, 38, 0.24)",
                line={"width": 0},
                name=f"P(USD/CLP > {format_clp(threshold_price_clp, decimals=0)}) = "
                f"{prob_exceed * 100:.1f}%",
                hoverinfo="skip",
            )
        )

    fig.add_vline(
        x=reference_price_clp,
        line_dash="dash",
        line_color="#475569",
        annotation_text=f"Hoy: {format_clp(reference_price_clp, decimals=2)}",
        annotation_position="top left",
    )
    fig.add_vline(
        x=threshold_price_clp,
        line_dash="solid",
        line_color="#dc2626",
        annotation_text=f"Umbral: {format_clp(threshold_price_clp, decimals=2)}",
        annotation_position="top right",
    )

    fig.update_layout(
        title=(
            f"Distribución explícita Student-t a h = {horizon_obs} obs. "
            f"(probabilidad de superar umbral: {prob_exceed * 100:.1f}%)"
        ),
        xaxis_title="Tipo de cambio proyectado (CLP/USD)",
        yaxis_title="Densidad relativa",
        xaxis={"tickprefix": "$", "separatethousands": True},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 75, "r": 20, "b": 45, "l": 65},
        height=350,
    )
    return fig


def build_calibration_curve_chart(
    calibration_df: pd.DataFrame,
    *,
    split_label: str,
    shock_threshold_pct: float,
) -> go.Figure:
    """Grafica curva de calibración (reliability diagram) para alertas de shock."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Calibración perfecta",
            line={"color": "#64748b", "dash": "dash", "width": 1.5},
            hoverinfo="skip",
        )
    )

    palette = ["#1d4ed8", "#d97706", "#0f766e", "#7c3aed"]
    for idx, (model_name, grp) in enumerate(calibration_df.groupby("model_name", sort=True)):
        ordered = grp.sort_values("mean_predicted_prob")
        hover_text = [
            (
                f"<b>{model_name}</b><br>"
                f"Prob. predicha media: {row.mean_predicted_prob * 100:.1f}%<br>"
                f"Frecuencia observada: {row.observed_frequency * 100:.1f}%<br>"
                f"Observaciones en bin: {int(row.n_obs)}"
            )
            for row in ordered.itertuples(index=False)
        ]
        fig.add_trace(
            go.Scatter(
                x=ordered["mean_predicted_prob"],
                y=ordered["observed_frequency"],
                mode="lines+markers",
                name=str(model_name),
                line={"color": palette[idx % len(palette)], "width": 2.2},
                marker={"size": 8},
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover_text,
            )
        )

    max_axis = min(
        1.0,
        max(
            0.55,
            float(
                max(
                    calibration_df["mean_predicted_prob"].max(),
                    calibration_df["observed_frequency"].max(),
                )
            )
            + 0.08,
        ),
    )
    fig.update_layout(
        title=(
            f"Curva de calibración — |retorno a 5 obs.| > "
            f"{shock_threshold_pct:.1f}% ({split_label})"
        ),
        xaxis_title="Probabilidad predicha promedio",
        yaxis_title="Frecuencia empírica observada",
        xaxis={"range": [0, max_axis], "tickformat": ".0%"},
        yaxis={"range": [0, max_axis], "tickformat": ".0%"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 75, "r": 20, "b": 45, "l": 65},
        height=370,
    )
    return fig


def build_feature_importance_chart(
    importance_df: pd.DataFrame,
    *,
    horizon_obs: int,
    top_n: int = 12,
) -> go.Figure:
    """Grafica importancias descriptivas (ganancia normalizada) de LightGBM cuantílico."""
    top = (
        importance_df.sort_values("importance_normalized", ascending=False)
        .head(top_n)
        .sort_values("importance_normalized", ascending=True)
    )
    fig = go.Figure(
        data=[
            go.Bar(
                x=top["importance_normalized"] * 100.0,
                y=top["feature_name"],
                orientation="h",
                marker_color="#2563eb",
                hovertemplate="<b>%{y}</b><br>Ganancia relativa: %{x:.1f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=(
            f"Top {len(top)} variables por ganancia relativa en LightGBM "
            f"(h = {horizon_obs} obs. — descriptivo, no causal)"
        ),
        xaxis_title="Participación en ganancia total (%)",
        yaxis_title="Variable causal",
        xaxis={"ticksuffix": "%"},
        margin={"t": 65, "r": 20, "b": 45, "l": 150},
        height=380,
        showlegend=False,
    )
    return fig


_EVENT_CATEGORY_COLORS: dict[str, str] = {
    "bcch": "#1d4ed8",
    "fed": "#dc2626",
    "hacienda": "#0f766e",
    "cobre": "#d97706",
    "economia_chile": "#7c3aed",
}


def build_events_timeline_chart(
    series_window_df: pd.DataFrame,
    events_window_df: pd.DataFrame,
    *,
    category_labels: dict[str, str],
    precision_labels: dict[str, str],
    selected_event_id: str | None = None,
) -> go.Figure:
    """Construye línea de tiempo USD/CLP con marcadores por categoría y precisión horaria."""
    fig = go.Figure()

    if not series_window_df.empty:
        ordered_s = series_window_df.sort_values("observation_date")
        fig.add_trace(
            go.Scatter(
                x=ordered_s["observation_date"],
                y=ordered_s["value"],
                mode="lines",
                name="Dólar observado BCCh",
                line={"color": "#334155", "width": 1.9},
                hovertemplate=(
                    "<b>%{x|%d-%m-%Y}</b><br>Dólar observado: $%{y:,.2f} CLP/USD<extra></extra>"
                ),
            )
        )

    mapped_events = (
        events_window_df.loc[events_window_df["market_obs_date"].notna()].copy()
        if not events_window_df.empty and "market_obs_date" in events_window_df.columns
        else pd.DataFrame()
    )

    if not mapped_events.empty:
        for (cat, prec), grp in mapped_events.groupby(
            ["category", "timestamp_precision"], sort=True
        ):
            cat_str = str(cat)
            prec_str = str(prec)
            color = _EVENT_CATEGORY_COLORS.get(cat_str, "#475569")
            is_exact = prec_str == "exact"
            cat_name = category_labels.get(cat_str, cat_str)
            prec_tag = "hora exacta" if is_exact else "solo fecha (conservador)"

            hover_text = [
                (
                    f"<b>{row.title}</b><br>"
                    f"Fuente: {row.source}<br>"
                    f"Categoría: {cat_name}<br>"
                    f"Precisión: {precision_labels.get(prec_str, prec_str)}<br>"
                    f"Publicación original: {row.published_at_raw} ({row.original_timezone})<br>"
                    f"Corte hábil BCCh: {row.market_obs_date.strftime('%d-%m-%Y')} "
                    f"({format_clp(row.anchor_price_clp, decimals=2)})<br>"
                    + (
                        f"Reacción +1 obs.: {row.post_1d_return_pct:+.2f}%"
                        if pd.notna(getattr(row, "post_1d_return_pct", float("nan")))
                        else "Reacción +1 obs.: n/d"
                    )
                    + (
                        f" · +5 obs.: {row.post_5d_return_pct:+.2f}%"
                        if pd.notna(getattr(row, "post_5d_return_pct", float("nan")))
                        else ""
                    )
                )
                for row in grp.itertuples(index=False)
            ]

            marker_cfg = (
                {
                    "symbol": "circle",
                    "size": 10,
                    "color": color,
                    "line": {"color": "#ffffff", "width": 1.5},
                }
                if is_exact
                else {
                    "symbol": "diamond-open",
                    "size": 11,
                    "color": color,
                    "line": {"color": color, "width": 2.4},
                }
            )

            fig.add_trace(
                go.Scatter(
                    x=grp["market_obs_date"],
                    y=grp["anchor_price_clp"],
                    mode="markers",
                    name=f"{cat_name} ({prec_tag})",
                    marker=marker_cfg,
                    hovertemplate="%{customdata}<extra></extra>",
                    customdata=hover_text,
                )
            )

        if selected_event_id:
            sel = mapped_events.loc[mapped_events["event_id"] == selected_event_id]
            if not sel.empty:
                s_row = sel.iloc[0]
                fig.add_trace(
                    go.Scatter(
                        x=[s_row["market_obs_date"]],
                        y=[s_row["anchor_price_clp"]],
                        mode="markers",
                        name="Evento seleccionado",
                        marker={
                            "symbol": "circle-open",
                            "size": 18,
                            "color": "#0f172a",
                            "line": {"color": "#0f172a", "width": 3},
                        },
                        hoverinfo="skip",
                    )
                )

    fig.update_layout(
        title=(
            "Línea de tiempo USD/CLP y eventos institucionales "
            "(descriptivo — no implica causalidad)"
        ),
        xaxis_title="Fecha de observación hábil BCCh (corte de disponibilidad)",
        yaxis_title="CLP por USD",
        yaxis={"tickprefix": "$", "separatethousands": True},
        hovermode="closest",
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "left", "x": 0},
        margin={"t": 65, "r": 20, "b": 110, "l": 70},
        height=490,
    )
    return fig


def build_event_window_chart(
    zoom_df: pd.DataFrame,
    *,
    event_title: str,
    market_obs_date_str: str,
    anchor_price_clp: float,
    precision_label: str,
    concurrent_events_count: int = 0,
) -> go.Figure:
    """Grafica la trayectoria local [-10, +20] obs. alrededor del corte del evento."""
    fig = go.Figure()
    hover_text = [
        (
            f"<b>t{int(row.rel_obs):+d} obs. ({row.observation_date.strftime('%d-%m-%Y')})</b><br>"
            f"Dólar observado: {format_clp(row.value, decimals=2)} CLP/USD<br>"
            f"Cambio vs. t0: {format_signed_clp(row.diff_from_anchor_clp, decimals=2)} "
            f"({row.cum_return_pct:+.2f}%)"
        )
        for row in zoom_df.itertuples(index=False)
    ]

    fig.add_trace(
        go.Scatter(
            x=zoom_df["rel_obs"],
            y=zoom_df["value"],
            mode="lines+markers",
            name="Dólar observado BCCh",
            line={"color": "#1d4ed8", "width": 2.2},
            marker={"size": 6},
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover_text,
        )
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Corte t0 ({market_obs_date_str})",
        annotation_position="top right",
    )
    fig.add_hline(
        y=anchor_price_clp,
        line_dash="dot",
        line_color="#64748b",
        line_width=1.2,
    )
    fig.add_vrect(
        x0=0,
        x1=min(5, int(zoom_df["rel_obs"].max())) if not zoom_df.empty else 5,
        fillcolor="rgba(220, 38, 38, 0.08)",
        line_width=0,
        annotation_text="Ventana +5 obs.",
        annotation_position="bottom right",
    )

    conc_note = (
        f" · {concurrent_events_count} evento(s) cercano(s) en ±2 obs."
        if concurrent_events_count > 0
        else ""
    )
    short_title = event_title if len(event_title) <= 78 else event_title[:77].rstrip() + "…"
    fig.update_layout(
        title=f"Ventana local alrededor del evento: {short_title}<br>"
        f"<sup>{precision_label}{conc_note} · Gráfico descriptivo (no causal)</sup>",
        xaxis_title="Observaciones hábiles relativas al corte efectivo t0",
        yaxis_title="CLP por USD",
        yaxis={"tickprefix": "$", "separatethousands": True},
        margin={"t": 85, "r": 20, "b": 45, "l": 70},
        height=370,
        showlegend=False,
    )
    return fig


def build_ablation_delta_chart(
    ablation_comp_df: pd.DataFrame,
    *,
    split_label: str,
) -> go.Figure:
    """Grafica Δ Pinball (Financieras+Texto − Financieras) con IC 95% por block bootstrap."""
    ordered = ablation_comp_df.sort_values("horizon_obs")
    labels = [f"h = {int(h)} obs." for h in ordered["horizon_obs"].tolist()]
    deltas = ordered["delta_pinball_vs_financial"].to_numpy(dtype=float)
    ci_low = ordered["ci95_low_vs_financial"].to_numpy(dtype=float)
    ci_high = ordered["ci95_high_vs_financial"].to_numpy(dtype=float)

    err_plus = np.maximum(0.0, ci_high - deltas)
    err_minus = np.maximum(0.0, deltas - ci_low)
    colors = [
        "#0f766e" if hi < 0.0 else ("#dc2626" if lo > 0.0 else "#475569")
        for lo, hi in zip(ci_low, ci_high, strict=True)
    ]
    hover = [
        (
            f"<b>h = {int(r.horizon_obs)} obs.</b><br>"
            f"Δ Pinball (Texto − Fin.): {r.delta_pinball_vs_financial:+.6f}<br>"
            f"IC 95% (block bootstrap): [{r.ci95_low_vs_financial:+.6f}, "
            f"{r.ci95_high_vs_financial:+.6f}]<br>"
            f"Eventos en partición: {int(r.n_events_in_split)} "
            f"({r.pct_cutoffs_with_event_20d:.1f}% de cortes con evento en 20 obs.)"
        )
        for r in ordered.itertuples(index=False)
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=deltas,
                marker_color=colors,
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": err_plus.tolist(),
                    "arrayminus": err_minus.tolist(),
                    "color": "#0f172a",
                    "thickness": 1.6,
                },
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover,
            )
        ]
    )
    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="#0f172a",
        annotation_text="0 = sin cambio (< 0 mejora con texto)",
        annotation_position="top left",
    )
    fig.update_layout(
        title=f"Efecto incremental del texto en Pinball Loss con IC 95% ({split_label})",
        xaxis_title="Horizonte (observaciones hábiles)",
        yaxis_title="Δ Mean Pinball Loss (menor es mejor)",
        margin={"t": 70, "r": 20, "b": 45, "l": 75},
        height=360,
        showlegend=False,
    )
    return fig


def build_audit_confidence_chart(audit_confidence_df: pd.DataFrame) -> go.Figure:
    """Compara confianza verbal reportada vs. concordancia humana real por tramo."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=audit_confidence_df["confidence_bucket"],
            y=audit_confidence_df["mean_verbal_confidence"] * 100.0,
            name="Confianza verbal media",
            marker_color="#94a3b8",
            hovertemplate="Tramo: %{x}<br>Confianza verbal: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=audit_confidence_df["confidence_bucket"],
            y=audit_confidence_df["observed_direction_agreement"] * 100.0,
            name="Concordancia humana observada",
            marker_color="#1d4ed8",
            hovertemplate="Tramo: %{x}<br>Acierto humano: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Verificación de confianza verbal vs. concordancia humana (no asumir calibración)",
        xaxis_title="Tramo de confianza verbal del extractor",
        yaxis_title="Porcentaje (%)",
        yaxis={"range": [0, 108], "ticksuffix": "%"},
        barmode="group",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 75, "r": 20, "b": 45, "l": 65},
        height=330,
    )
    return fig
