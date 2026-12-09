"""Página «Historia» — Etapa 1: Radar histórico del USD/CLP."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = APP_DIR.parent / "src"
for _path in (SRC_DIR, APP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from components.charts import (  # noqa: E402
    build_daily_returns_chart,
    build_history_line_chart,
)
from components.credentials import resolve_bcch_credentials  # noqa: E402
from radar_dolar.config import DEFAULT_SETTINGS  # noqa: E402
from radar_dolar.features import (  # noqa: E402
    compute_history_metrics,
    get_period_bounds,
    prepare_export_csv,
)
from radar_dolar.ingestion import BCCH_SOURCE_NAME, BCChCredentials  # noqa: E402
from radar_dolar.pipelines import (  # noqa: E402
    DEFAULT_HISTORY_START_DATE,
    HistoryLoadOutcome,
    get_usd_clp_history_with_fallback,
)
from radar_dolar.scenarios import format_clp, format_signed_clp  # noqa: E402

PERIOD_PRESETS: tuple[str, ...] = ("1M", "3M", "6M", "YTD", "1A", "3A", "5A", "Todo")


@st.cache_data(ttl=3600, show_spinner="Consultando serie histórica del BCCh...")
def _load_history_outcome(
    token: str | None,
    user: str | None,
    password: str | None,
) -> HistoryLoadOutcome:
    creds = BCChCredentials(token=token, user=user, password=password)
    return get_usd_clp_history_with_fallback(
        credentials=creds,
        series_id=DEFAULT_SETTINGS.series_id,
        start_date=DEFAULT_HISTORY_START_DATE,
        timezone=DEFAULT_SETTINGS.timezone,
        cutoff_hour=DEFAULT_SETTINGS.cutoff_hour,
    )


def _render_history_status(outcome: HistoryLoadOutcome) -> None:
    meta = outcome.metadata
    if outcome.mode == "live":
        st.success(f"**Serie histórica en vivo (BCCh)** — {outcome.message}")
    elif outcome.mode == "processed_fallback":
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.warning(f"**Serie procesada local (desactualizada)** — {outcome.message}{detail}")
    else:
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.info(f"**Serie histórica no disponible** — {outcome.message}{detail}")

    if meta:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.caption("Fuente y serie")
            st.markdown(f"**{BCCH_SOURCE_NAME}**  \nSerie: `{meta.get('series_id', 'n/d')}`")
        with c2:
            st.caption("Cobertura disponible")
            st.markdown(
                f"`{meta.get('min_date', 'n/d')}` → `{meta.get('max_date', 'n/d')}`  \n"
                f"{meta.get('total_observations', 0):,} observaciones válidas".replace(",", ".")
            )
        with c3:
            st.caption("Última actualización")
            st.markdown(
                f"Santiago: `{str(meta.get('retrieved_at_santiago', 'n/d'))[:19]}`  \n"
                f"Versión: `{meta.get('version', 'n/d')}`"
            )


def main() -> None:
    st.set_page_config(
        page_title="Historia — Radar de shocks USD/CLP",
        page_icon="📈",
        layout="wide",
    )

    st.title("Radar histórico USD/CLP")
    st.markdown(
        "Explora la evolución del **dólar observado del Banco Central de Chile** "
        f"(`{DEFAULT_SETTINGS.series_id}`), revisa variaciones porcentuales, episodios de mayor "
        "movimiento y días sin observación publicada."
    )

    creds = resolve_bcch_credentials()
    h_col, btn_col = st.columns([5, 1])
    with btn_col:
        if st.button("Actualizar historia", use_container_width=True):
            _load_history_outcome.clear()
    with h_col:
        st.subheader("1. Estado de la serie y calidad de datos")

    outcome = _load_history_outcome(creds.token, creds.user, creds.password)
    _render_history_status(outcome)

    if outcome.df is None or outcome.df.empty:
        st.warning(
            "Para activar la exploración histórica, configura `BCCH_TOKEN` en `.env` o "
            "`.streamlit/secrets.toml`, o ejecuta `uv run python scripts/ingest_bcch.py`."
        )
        return

    df = outcome.df
    min_available: date = df["observation_date"].iloc[0]
    max_available: date = df["observation_date"].iloc[-1]

    st.divider()
    st.subheader("2. Selección de periodo y gráfico interactivo")

    ctl1, ctl2, ctl3 = st.columns([2, 2, 1])
    with ctl1:
        preset = st.selectbox(
            "Ventana rápida",
            options=list(PERIOD_PRESETS),
            index=PERIOD_PRESETS.index("1A"),
            help="Selecciona un rango predefinido o ajústalo manualmente a la derecha.",
        )
    preset_start, preset_end = get_period_bounds(
        preset,
        min_available=min_available,
        max_available=max_available,
    )

    with ctl2:
        selected_range = st.date_input(
            "Rango de fechas (editable)",
            value=(preset_start, preset_end),
            min_value=min_available,
            max_value=max_available,
            format="DD/MM/YYYY",
        )

    with ctl3:
        top_n = st.slider(
            "Episodios destacados",
            min_value=3,
            max_value=15,
            value=8,
            help="Cantidad de jornadas con mayor variación porcentual absoluta a marcar.",
        )

    if isinstance(selected_range, tuple) and len(selected_range) == 2:
        start_date, end_date = selected_range
    else:
        start_date, end_date = preset_start, preset_end

    if start_date > end_date:
        st.error("La fecha inicial no puede ser posterior a la fecha final.")
        return

    try:
        summary = compute_history_metrics(
            df,
            start_date=start_date,
            end_date=end_date,
            top_n_episodes=top_n,
        )
    except ValueError as exc:
        st.warning(str(exc))
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Último valor ({summary.last_date.strftime('%d-%m-%Y')})",
        format_clp(summary.last_value, decimals=2),
        delta=f"{summary.pct_change:+.2f}% ({format_signed_clp(summary.abs_change_clp, 2)})",
    )
    m2.metric(
        "Mínimo del periodo",
        format_clp(summary.min_value, decimals=2),
        delta=summary.min_date.strftime("%d-%m-%Y"),
        delta_color="off",
    )
    m3.metric(
        "Máximo del periodo",
        format_clp(summary.max_value, decimals=2),
        delta=summary.max_date.strftime("%d-%m-%Y"),
        delta_color="off",
    )
    vol_label = (
        f"{summary.daily_volatility_pct:.2f}% desv. diaria"
        if summary.daily_volatility_pct is not None
        else "n/d"
    )
    m4.metric(
        "Observaciones disponibles",
        f"{summary.n_observations:,}".replace(",", "."),
        delta=f"{vol_label} · {summary.missing_weekdays_count} días háb. sin dato",
        delta_color="off",
    )

    highlight = st.checkbox("Marcar episodios de mayor movimiento diario en el gráfico", value=True)
    st.plotly_chart(
        build_history_line_chart(summary, highlight_episodes=highlight),
        use_container_width=True,
    )
    st.plotly_chart(build_daily_returns_chart(summary), use_container_width=True)

    st.divider()
    st.subheader("3. Episodios de mayor movimiento diario")
    st.caption(
        "Ranking descriptivo por magnitud absoluta de variación diaria (`|cambio %|`) dentro de la "
        "ventana elegida. Los movimientos observados son descriptivos y no implican causalidad."
    )

    if not summary.top_episodes_df.empty:
        ep_rows = [
            {
                "Fecha": row.observation_date.strftime("%d-%m-%Y"),
                "Observación previa": (
                    row.prev_date.strftime("%d-%m-%Y") if pd.notna(row.prev_date) else "n/d"
                ),
                "Valor previo (CLP/USD)": format_clp(row.prev_value, decimals=2),
                "Valor observado (CLP/USD)": format_clp(row.value, decimals=2),
                "Cambio diario (CLP)": format_signed_clp(row.daily_diff_clp, decimals=2),
                "Cambio diario (%)": f"{row.daily_pct_change:+.2f}%",
            }
            for row in summary.top_episodes_df.itertuples(index=False)
        ]
        st.dataframe(pd.DataFrame(ep_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("4. Consulta por fecha exacta, últimos valores y descarga CSV")

    lookup_col, dl_col = st.columns([2, 1])
    with lookup_col:
        query_date = st.date_input(
            "Consultar el valor exacto de un día",
            value=summary.last_date,
            min_value=min_available,
            max_value=max_available,
            format="DD/MM/YYYY",
            key="exact_day_lookup",
        )
        exact_match = df.loc[df["observation_date"] == query_date]
        if not exact_match.empty:
            row = exact_match.iloc[0]
            st.success(
                f"**{query_date.strftime('%d-%m-%Y')}:** "
                f"{format_clp(float(row['value']), decimals=2)} CLP/USD "
                f"(serie `{row['series_id']}`)."
            )
        else:
            prev_rows = df.loc[df["observation_date"] < query_date]
            prev_hint = ""
            if not prev_rows.empty:
                prev_row = prev_rows.iloc[-1]
                prev_date_str = prev_row["observation_date"].strftime("%d-%m-%Y")
                prev_val_str = format_clp(float(prev_row["value"]), decimals=2)
                prev_hint = (
                    f" Última observación previa: **{prev_date_str}** ({prev_val_str} CLP/USD)."
                )
            st.info(
                f"Sin dato publicado para **{query_date.strftime('%d-%m-%Y')}** "
                f"(fin de semana, feriado bancario o laguna).{prev_hint}"
            )

    with dl_col:
        csv_bytes = prepare_export_csv(summary.window_df)
        filename = (
            f"usd_clp_bcch_{summary.first_date.isoformat()}_{summary.last_date.isoformat()}.csv"
        )
        st.markdown("**Exportar ventana seleccionada**")
        st.download_button(
            label=f"Descargar CSV ({summary.n_observations} filas)",
            data=csv_bytes,
            file_name=filename,
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(
            "Incluye serie `F073.TCO.PRE.Z.D`, variaciones diarias y metadatos de procedencia. "
            "Uso sujeto a términos de la BDE del BCCh."
        )

    st.markdown("**Últimas 30 observaciones de la ventana**")
    recent = summary.window_df.tail(30).iloc[::-1]
    recent_rows = [
        {
            "Fecha": row.observation_date.strftime("%d-%m-%Y"),
            "Dólar observado (CLP/USD)": format_clp(row.value, decimals=2),
            "Cambio diario (CLP)": (
                format_signed_clp(row.daily_diff_clp, decimals=2)
                if pd.notna(row.daily_diff_clp)
                else "n/d"
            ),
            "Cambio diario (%)": (
                f"{row.daily_pct_change:+.2f}%" if pd.notna(row.daily_pct_change) else "n/d"
            ),
        }
        for row in recent.itertuples(index=False)
    ]
    st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)

    with st.expander("Calidad de datos, lagunas y notas del pipeline"):
        val_meta = outcome.metadata.get("validation", {})
        st.markdown(
            f"""
            - **Reglas de validación aplicadas:** fecha única, valores estrictamente positivos y
              finitos, orden cronológico, separación de registros en cuarentena y detección de días
              hábiles (lunes a viernes) sin observación.
            - **Resumen de la última ingesta:**
              `{val_meta.get("valid_rows", len(df))}` filas válidas,
              `{val_meta.get("quarantined_rows", 0)}` en cuarentena,
              `{val_meta.get("duplicate_dates_removed", 0)}` fechas duplicadas eliminadas.
            - **Lagunas / feriados bancarios en la ventana seleccionada:**
              `{summary.missing_weekdays_count}` días de lunes a viernes sin dato publicado.
            - **Próximas series (cobre y dólar global):** se incorporarán solo tras confirmar
              fuente oficial, frecuencia, licencia y hora exacta de disponibilidad, indicando
              diferencias de horario y calendario.
            """
        )
        if summary.missing_weekdays:
            sample = ", ".join(d.strftime("%d-%m-%Y") for d in summary.missing_weekdays[-15:])
            st.caption(f"Últimos días hábiles sin observación en la ventana (máx. 15): {sample}")


if __name__ == "__main__":
    main()
