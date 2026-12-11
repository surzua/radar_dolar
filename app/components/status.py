"""Bloques de estado de fuente, frescura y metadatos para la app."""

from __future__ import annotations

import streamlit as st

from radar_dolar.config import DEFAULT_SETTINGS
from radar_dolar.ingestion import BCCH_SOURCE_NAME, FetchOutcome
from radar_dolar.ops import ForecastFreshnessDecision
from radar_dolar.scenarios import format_clp


def render_forecast_freshness_banner(decision: ForecastFreshnessDecision) -> None:
    """Muestra el estado de frescura y la compuerta de degradación controlada."""
    if decision.status == "healthy":
        st.success(f"**Política de frescura: Vigente** — {decision.reason}")
    elif decision.status == "warning":
        st.warning(f"**Política de frescura: Aviso de antigüedad** — {decision.reason}")
    else:
        st.error(
            f"**Política de frescura: Pronósticos operativos desactivados** — {decision.reason}"
        )


def render_source_status(outcome: FetchOutcome) -> None:
    """Muestra fuente, fecha de observación, zona horaria y estado de actualización."""
    obs = outcome.observation

    if outcome.mode == "live" and obs is not None:
        st.success(f"**Estado de datos: En vivo (BCCh)** — {outcome.message}")
    elif outcome.mode == "snapshot_fallback" and obs is not None:
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.warning(f"**Estado de datos: Snapshot desactualizado** — {outcome.message}{detail}")
    else:
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.info(f"**Estado de datos: Modo manual** — {outcome.message}{detail}")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.caption("Fuente oficial de referencia")
        st.markdown(f"**{BCCH_SOURCE_NAME}**  \nSerie: `{DEFAULT_SETTINGS.series_id}`")

    with col2:
        st.caption("Último dólar observado disponible")
        if obs is not None:
            stale_tag = " *(desactualizado)*" if obs.is_stale else ""
            st.markdown(
                f"**{format_clp(obs.value_clp, decimals=2)} CLP/USD**{stale_tag}  \n"
                f"Fecha observación: `{obs.observation_date.strftime('%d-%m-%Y')}`"
            )
        else:
            st.markdown("**No disponible en esta sesión**  \nUsando referencia manual editable")

    with col3:
        st.caption("Hora de actualización y corte")
        if obs is not None:
            local_ts = obs.retrieved_at_local.strftime("%d-%m-%Y %H:%M:%S")
            utc_ts = obs.retrieved_at_utc.strftime("%Y-%m-%d %H:%M UTC")
            st.markdown(
                f"Consultado: `{local_ts}` (`{obs.timezone}`)  \n"
                f"UTC: `{utc_ts}` · Corte diario: `{DEFAULT_SETTINGS.cutoff_hour:02d}:00`"
            )
        else:
            st.markdown(
                f"Zona horaria: `{DEFAULT_SETTINGS.timezone}`  \n"
                f"Corte diario definido: `{DEFAULT_SETTINGS.cutoff_hour:02d}:00`"
            )
