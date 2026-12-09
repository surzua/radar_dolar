"""Página «Eventos» — Etapa 4: Cronología navegable de eventos y reacciones descriptivas."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = APP_DIR.parent / "src"
for _path in (SRC_DIR, APP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from components.charts import (  # noqa: E402
    build_event_window_chart,
    build_events_timeline_chart,
)
from components.credentials import resolve_bcch_credentials  # noqa: E402
from radar_dolar.config import DEFAULT_SETTINGS  # noqa: E402
from radar_dolar.ingestion import BCChCredentials  # noqa: E402
from radar_dolar.news import (  # noqa: E402
    CATEGORY_LABELS,
    PRECISION_LABELS,
    enrich_events_with_market_reactions,
    extract_event_zoom_window,
    load_events_config,
)
from radar_dolar.pipelines import (  # noqa: E402
    DEFAULT_HISTORY_START_DATE,
    EventsLoadOutcome,
    HistoryLoadOutcome,
    get_events_with_fallback,
    get_usd_clp_history_with_fallback,
)
from radar_dolar.scenarios import format_signed_clp  # noqa: E402


@st.cache_data(ttl=3600, show_spinner="Cargando serie histórica BCCh...")
def _load_history(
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


@st.cache_data(ttl=1800, show_spinner="Actualizando corpus institucional de eventos...")
def _load_events(fetch_live_feeds: bool = True) -> EventsLoadOutcome:
    cfg = load_events_config()
    return get_events_with_fallback(config=cfg, fetch_live_feeds=fetch_live_feeds)


def _format_window_metric(ret_pct: float, diff_clp: float) -> tuple[str, str]:
    if pd.isna(ret_pct) or pd.isna(diff_clp):
        return "n/d", "Sin observaciones suficientes"
    return f"{ret_pct:+.2f}%", format_signed_clp(diff_clp, decimals=2)


def _select_period_bounds(
    period_choice: str,
    min_date: date,
    max_date: date,
) -> tuple[date, date]:
    if period_choice == "1A":
        return max(min_date, max_date - timedelta(days=365)), max_date
    if period_choice == "3A":
        return max(min_date, max_date - timedelta(days=365 * 3)), max_date
    if period_choice == "5A":
        return max(min_date, max_date - timedelta(days=365 * 5)), max_date
    return min_date, max_date


def main() -> None:
    st.set_page_config(
        page_title="Eventos — Radar de shocks USD/CLP",
        page_icon="🗓️",
        layout="wide",
    )

    st.title("Cronología de eventos y reacciones observadas")
    st.markdown(
        "Explora comunicados institucionales y hitos económicos (BCCh, Fed, Hacienda, cobre y "
        "economía chilena) junto al comportamiento del dólar observado (`F073.TCO.PRE.Z.D`) "
        "en ventanas fijas antes y después. **Un gráfico alrededor de un evento es estrictamente "
        "descriptivo: otros eventos simultáneos pueden haber ocurrido en paralelo y no implica "
        "causalidad.**"
    )

    creds = resolve_bcch_credentials()
    cfg = load_events_config()

    h_col, btn_col = st.columns([5, 1])
    with btn_col:
        if st.button("Actualizar eventos", use_container_width=True):
            _load_events.clear()
            _load_history.clear()
    with h_col:
        st.subheader("1. Estado del corpus, fuentes y política de licencias")

    history_outcome = _load_history(creds.token, creds.user, creds.password)
    events_outcome = _load_events(fetch_live_feeds=True)

    if events_outcome.df is None or events_outcome.df.empty:
        st.error(f"**Corpus de eventos no disponible** — {events_outcome.message}")
        return

    if events_outcome.mode == "live_feeds_plus_curated":
        st.success(f"**Corpus actualizado (curado + feeds oficiales)** — {events_outcome.message}")
    else:
        detail = (
            f" Detalle técnico: `{events_outcome.error_detail}`."
            if events_outcome.error_detail
            else ""
        )
        st.warning(f"**Modo respaldo curado** — {events_outcome.message}{detail}")

    if history_outcome.df is None or history_outcome.df.empty:
        st.warning(
            "La serie histórica BCCh no está disponible en este momento; se muestran los metadatos "
            "del corpus sin cálculo de reacciones de mercado."
        )
        series_df = pd.DataFrame(columns=["observation_date", "value"])
    else:
        series_df = history_outcome.df.copy()
        series_df["observation_date"] = pd.to_datetime(series_df["observation_date"]).dt.date

    enriched_df = enrich_events_with_market_reactions(
        events_outcome.df,
        series_df,
        pre_windows_obs=cfg.pre_windows_obs,
        post_windows_obs=cfg.post_windows_obs,
        concurrent_window_obs=cfg.concurrent_window_obs,
    )

    meta = events_outcome.metadata
    prec_counts = meta.get("by_precision", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eventos verificados", int(meta.get("total_events", len(enriched_df))))
    c2.metric("Hora exacta verificada", int(prec_counts.get("exact", 0)))
    c3.metric("Solo fecha (corte conservador)", int(prec_counts.get("date_only_conservative", 0)))
    c4.metric(
        "Captura (America/Santiago)",
        str(meta.get("captured_at_santiago", "n/d"))[:16],
    )
    st.caption(
        "Solo se almacenan metadatos, licencias, enlaces oficiales y extractos breves cuando la "
        "fuente institucional lo permite. No se redistribuyen textos completos protegidos."
    )

    st.divider()
    st.subheader("2. Filtros de periodo, categoría y búsqueda por fecha")

    if not series_df.empty:
        global_min = series_df["observation_date"].min()
        global_max = series_df["observation_date"].max()
    else:
        global_min = enriched_df["published_date"].min()
        global_max = enriched_df["published_date"].max()

    f1, f2, f3 = st.columns([2, 3, 2])
    with f1:
        period_choice = st.selectbox(
            "Ventana de línea de tiempo",
            options=["Todo", "5A", "3A", "1A", "Rango libre"],
            index=0,
        )
        if period_choice == "Rango libre":
            date_range = st.date_input(
                "Rango de fechas",
                value=(max(global_min, date(2022, 1, 1)), global_max),
                min_value=global_min,
                max_value=global_max,
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_date, end_date = date_range[0], date_range[1]
            else:
                start_date, end_date = global_min, global_max
        else:
            start_date, end_date = _select_period_bounds(period_choice, global_min, global_max)

    with f2:
        available_cats = sorted(enriched_df["category"].unique().tolist())
        selected_cats = st.multiselect(
            "Categorías de eventos",
            options=available_cats,
            default=available_cats,
            format_func=lambda c: CATEGORY_LABELS.get(c, c),
        )

    with f3:
        precision_filter = st.selectbox(
            "Precisión horaria",
            options=["all", "exact", "date_only_conservative"],
            format_func=lambda p: (
                "Todas (exacta + conservadora)" if p == "all" else PRECISION_LABELS.get(p, p)
            ),
        )

    mask = (
        (enriched_df["published_date"] >= start_date)
        & (enriched_df["published_date"] <= end_date)
        & (enriched_df["category"].isin(selected_cats))
    )
    if precision_filter != "all":
        mask &= enriched_df["timestamp_precision"] == precision_filter

    filtered_events = (
        enriched_df.loc[mask]
        .sort_values(["published_date", "available_cutoff_date"], ascending=False)
        .reset_index(drop=True)
    )

    series_window = (
        series_df.loc[
            (series_df["observation_date"] >= start_date)
            & (series_df["observation_date"] <= end_date)
        ]
        if not series_df.empty
        else series_df
    )

    if filtered_events.empty:
        st.info("No hay eventos que coincidan con los filtros seleccionados.")
        return

    # Selección de evento por fecha objetivo o selector directo
    s1, s2 = st.columns([2, 4])
    with s1:
        use_date_jump = st.checkbox("Ir al evento más cercano a una fecha", value=False)
        target_jump_date = (
            st.date_input(
                "Fecha de consulta",
                value=filtered_events["published_date"].iloc[0],
                min_value=start_date,
                max_value=end_date,
            )
            if use_date_jump
            else None
        )

    default_event_idx = 0
    if target_jump_date is not None:
        distances = filtered_events["published_date"].apply(
            lambda d: abs((d - target_jump_date).days)
        )
        default_event_idx = int(distances.idxmin())

    event_labels = [
        (
            f"{row.published_date.isoformat()} · "
            f"[{CATEGORY_LABELS.get(row.category, row.category).split(' ')[0]}] "
            f"{row.title[:85]}"
        )
        for row in filtered_events.itertuples(index=False)
    ]
    with s2:
        selected_idx = st.selectbox(
            "Evento seleccionado para inspección detallada",
            options=list(range(len(filtered_events))),
            index=default_event_idx,
            format_func=lambda idx: event_labels[idx],
        )

    selected_event = filtered_events.iloc[selected_idx]

    st.divider()
    st.subheader("3. Línea de tiempo navegable (USD/CLP + marcadores)")
    st.plotly_chart(
        build_events_timeline_chart(
            series_window,
            filtered_events,
            category_labels=CATEGORY_LABELS,
            precision_labels=PRECISION_LABELS,
            selected_event_id=str(selected_event["event_id"]),
        ),
        use_container_width=True,
    )
    st.caption(
        "**Cómo leer los marcadores:** círculo sólido = hora y zona horaria verificadas; "
        "rombo hueco = solo fecha disponible (ubicado tras el siguiente corte conservador 18:00 "
        "America/Santiago). El anillo negro resalta el evento seleccionado abajo."
    )

    st.divider()
    st.subheader("4. Ficha del evento y reacción descriptiva en ventanas fijas")

    info_col, link_col = st.columns([4, 1])
    with info_col:
        st.markdown(f"### {selected_event['title']}")
        prec_str = str(selected_event["timestamp_precision"])
        cat_str = str(selected_event["category"])
        st.markdown(
            f"- **Fuente:** {selected_event['source']} (`{selected_event['origin']}`)\n"
            f"- **Categoría:** {CATEGORY_LABELS.get(cat_str, cat_str)}\n"
            f"- **Publicación original:** `{selected_event['published_at_raw']}` "
            f"(`{selected_event['original_timezone']}`) — "
            f"**{PRECISION_LABELS.get(prec_str, prec_str)}**\n"
            f"- **Disponibilidad al corte (18:00 Santiago):** "
            f"`{selected_event['available_cutoff_date']}` → observación BCCh `t0`: "
            f"`{selected_event['market_obs_date'] or 'fuera de rango actual'}`\n"
            f"- **Licencia / uso:** {selected_event['license_note']}"
        )
        if selected_event["excerpt"]:
            st.caption(f"Resumen / extracto permitido: {selected_event['excerpt']}")
    with link_col:
        st.link_button(
            "Abrir fuente oficial ↗",
            url=str(selected_event["url"]),
            use_container_width=True,
            type="primary",
        )

    conc_count = int(selected_event.get("concurrent_events_count", 0))
    if conc_count > 0:
        st.info(
            f"**Eventos concurrentes detectados:** existen **{conc_count}** otro(s) evento(s) "
            f"del corpus dentro de `±{cfg.concurrent_window_obs}` observaciones hábiles de `t0`. "
            "Los movimientos mostrados reflejan todo lo ocurrido en esa ventana, no un efecto "
            "aislado de este comunicado."
        )

    # Tarjetas de reacción en ventanas predefinidas
    w_cols = st.columns(5)
    window_specs = [
        ("Pre -5 obs.", "pre_5d_return_pct", "pre_5d_diff_clp"),
        ("Pre -1 obs.", "pre_1d_return_pct", "pre_1d_diff_clp"),
        ("Post +1 obs.", "post_1d_return_pct", "post_1d_diff_clp"),
        ("Post +5 obs.", "post_5d_return_pct", "post_5d_diff_clp"),
        ("Post +20 obs.", "post_20d_return_pct", "post_20d_diff_clp"),
    ]
    for col, (label, ret_col, diff_col) in zip(w_cols, window_specs, strict=True):
        val_txt, delta_txt = _format_window_metric(
            selected_event.get(ret_col, float("nan")),
            selected_event.get(diff_col, float("nan")),
        )
        col.metric(label, val_txt, delta=delta_txt, delta_color="off")

    obs_idx = int(selected_event.get("market_obs_index", -1))
    if not series_df.empty and obs_idx >= 0:
        zoom_df = extract_event_zoom_window(
            series_df,
            market_obs_index=obs_idx,
            pre_obs=cfg.zoom_pre_obs,
            post_obs=cfg.zoom_post_obs,
        )
        if not zoom_df.empty:
            st.plotly_chart(
                build_event_window_chart(
                    zoom_df,
                    event_title=str(selected_event["title"]),
                    market_obs_date_str=str(selected_event["market_obs_date"]),
                    anchor_price_clp=float(selected_event["anchor_price_clp"]),
                    precision_label=PRECISION_LABELS.get(
                        str(selected_event["timestamp_precision"]),
                        str(selected_event["timestamp_precision"]),
                    ),
                    concurrent_events_count=conc_count,
                ),
                use_container_width=True,
            )

    st.divider()
    st.subheader("5. Catálogo navegable y descarga con procedencia")

    table_df = pd.DataFrame(
        [
            {
                "Fecha pub.": r.published_date,
                "Corte BCCh (t0)": r.market_obs_date,
                "Categoría": CATEGORY_LABELS.get(str(r.category), str(r.category)),
                "Precisión": PRECISION_LABELS.get(
                    str(r.timestamp_precision), str(r.timestamp_precision)
                ),
                "Título": r.title,
                "Fuente": r.source,
                "Post +1 obs.": (
                    f"{r.post_1d_return_pct:+.2f}%" if pd.notna(r.post_1d_return_pct) else "n/d"
                ),
                "Post +5 obs.": (
                    f"{r.post_5d_return_pct:+.2f}%" if pd.notna(r.post_5d_return_pct) else "n/d"
                ),
                "Enlace oficial": r.url,
            }
            for r in filtered_events.itertuples(index=False)
        ]
    )
    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Enlace oficial": st.column_config.LinkColumn(
                "Fuente oficial",
                display_text="Abrir ↗",
            )
        },
    )

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label=f"Descargar eventos filtrados ({len(filtered_events)} filas, CSV)",
            data=filtered_events.to_csv(index=False).encode("utf-8"),
            file_name=f"{meta.get('corpus_id', 'events_v1')}_metadata.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        jsonl_payload = "\n".join(
            filtered_events.astype(object)
            .where(pd.notna(filtered_events), None)
            .to_json(orient="records", lines=True, date_format="iso")
            .splitlines()
        )
        st.download_button(
            label="Descargar dataset de metadatos (JSONL)",
            data=(jsonl_payload + "\n").encode("utf-8"),
            file_name=f"{meta.get('corpus_id', 'events_v1')}_metadata.jsonl",
            mime="application/x-ndjson",
            use_container_width=True,
        )

    with st.expander(
        "Metodología de disponibilidad horaria, rezago BCCh y límites", expanded=False
    ):
        st.markdown(
            """
            - **Corte diario (`18:00 America/Santiago`):** si un evento cuenta con hora y zona
              horaria verificadas y se publicó antes de las 18:00 de Santiago, se asigna al corte
              de ese día; si ocurrió a las 18:00 o después, pasa al día calendario siguiente.
            - **Horarios inciertos (`date_only_conservative`):** cuando solo existe la fecha sin
              hora confirmada, se aplica la regla conservadora del roadmap y el evento queda
              disponible **después** del siguiente corte para evitar filtración en modelos futuros.
            - **Rezago natural del dólar observado (`F073.TCO.PRE.Z.D`):** esta serie refleja el
              promedio ponderado del mercado cambiario formal del **día hábil bancario anterior**,
              por lo que un anuncio durante la jornada de `t0` suele reflejarse primero en `t0 + 1`.
            - **Interpretación no causal:** las ventanas `[-5, -1, +1, +5, +20]` observaciones son
              descriptivas y no aislan el evento de otras noticias o factores globales simultáneos.
              Ver `docs/metodologia_eventos.md`.
            """
        )


if __name__ == "__main__":
    main()
