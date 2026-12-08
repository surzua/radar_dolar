"""Aplicación principal de Radar de shocks USD/CLP (Etapa 0)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.charts import build_scenario_comparison_chart  # noqa: E402
from components.status import render_source_status  # noqa: E402
from radar_dolar.config import DEFAULT_SETTINGS  # noqa: E402
from radar_dolar.ingestion import (  # noqa: E402
    BCChCredentials,
    FetchOutcome,
    get_latest_usd_clp_with_fallback,
)
from radar_dolar.scenarios import (  # noqa: E402
    ScenarioInput,
    format_clp,
    format_signed_clp,
    format_usd,
    simulate_usd_clp,
)

load_dotenv()


def _resolve_bcch_credentials() -> BCChCredentials:
    """Lee credenciales BCCh desde st.secrets (prioridad) o variables de entorno."""
    merged: dict[str, str] = {
        key: value
        for key in ("BCCH_TOKEN", "BCCH_USER", "BCCH_PASSWORD")
        if (value := os.getenv(key))
    }
    try:
        for key in ("BCCH_TOKEN", "BCCH_USER", "BCCH_PASSWORD"):
            if key in st.secrets and st.secrets[key]:
                merged[key] = str(st.secrets[key])
    except Exception:
        # Sin archivo .streamlit/secrets.toml local: continúa con variables de entorno.
        pass
    return BCChCredentials.from_mapping(merged)


@st.cache_data(ttl=900, show_spinner=False)
def _load_bcch_outcome(
    token: str | None,
    user: str | None,
    password: str | None,
) -> FetchOutcome:
    creds = BCChCredentials(token=token, user=user, password=password)
    return get_latest_usd_clp_with_fallback(
        credentials=creds,
        series_id=DEFAULT_SETTINGS.series_id,
        timezone=DEFAULT_SETTINGS.timezone,
    )


def _default_scenarios_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Escenario": f"Escenario {idx}", "Tasa (CLP/USD)": float(rate)}
            for idx, rate in enumerate(DEFAULT_SETTINGS.default_scenario_rates_clp, start=1)
        ]
    )


def _extract_scenarios(edited_df: pd.DataFrame) -> tuple[list[ScenarioInput], list[str]]:
    scenarios: list[ScenarioInput] = []
    warnings: list[str] = []

    for idx, row in edited_df.iterrows():
        raw_label = row.get("Escenario")
        raw_rate = row.get("Tasa (CLP/USD)")

        if pd.isna(raw_label) and pd.isna(raw_rate):
            continue

        label = str(raw_label).strip() if not pd.isna(raw_label) else f"Escenario {int(idx) + 1}"
        if not label:
            label = f"Escenario {int(idx) + 1}"

        if pd.isna(raw_rate):
            warnings.append(f"Fila «{label}» omitida: falta ingresar la tasa CLP/USD.")
            continue

        try:
            rate = float(raw_rate)
            scenarios.append(ScenarioInput(label=label, rate_clp_per_usd=rate))
        except (TypeError, ValueError):
            warnings.append(f"Fila «{label}» omitida: la tasa debe ser un número mayor que 0.")

    return scenarios, warnings


def main() -> None:
    st.set_page_config(
        page_title="Radar de shocks USD/CLP",
        page_icon="💱",
        layout="wide",
    )

    st.title("Radar de shocks USD/CLP")
    st.markdown(
        "**¿Cuánto valdría una obligación o ahorro en dólares bajo distintos tipos de cambio?**  \n"
        "Plataforma pública, gratuita y reproducible para explorar escenarios USD/CLP. "
        "*Los escenarios son ejercicios ilustrativos y condicionales, no pronósticos ni asesoría "
        "financiera.*"
    )

    creds = _resolve_bcch_credentials()
    header_col, refresh_col = st.columns([5, 1])
    with refresh_col:
        if st.button("Actualizar BCCh", use_container_width=True):
            _load_bcch_outcome.clear()

    outcome = _load_bcch_outcome(creds.token, creds.user, creds.password)
    with header_col:
        st.subheader("1. Referencia y estado de la fuente")
    render_source_status(outcome)

    st.divider()
    st.subheader("2. Simulador condicional de escenarios USD/CLP")

    suggested_reference = (
        round(outcome.observation.value_clp, 2)
        if outcome.observation is not None
        else float(DEFAULT_SETTINGS.default_scenario_rates_clp[0])
    )

    input_col1, input_col2 = st.columns(2)
    with input_col1:
        amount_usd = st.number_input(
            "Monto en dólares (USD)",
            min_value=1.0,
            max_value=1_000_000_000.0,
            value=1000.0,
            step=100.0,
            format="%.2f",
            help="Monto fijo en USD a convertir (sin intereses, amortización ni comisiones).",
        )

    with input_col2:
        reference_rate = st.number_input(
            "Tipo de cambio de referencia (CLP/USD)",
            min_value=1.0,
            max_value=100_000.0,
            value=suggested_reference,
            step=5.0,
            format="%.2f",
            help=(
                "Tasa base para calcular la diferencia en CLP de cada escenario. "
                "Puedes modificarla libremente."
            ),
        )
        if outcome.observation is None:
            st.caption("Referencia inicial ilustrativa (modo manual editable).")
        elif abs(reference_rate - outcome.observation.value_clp) > 0.01:
            st.caption(
                "Referencia editada manualmente (difiere del último dólar observado BCCh: "
                f"{format_clp(outcome.observation.value_clp, decimals=2)} CLP/USD)."
            )
        else:
            st.caption(
                f"Usando último dólar observado BCCh ({outcome.observation.observation_date})."
            )

    st.markdown("**Escenarios editables (valores ilustrativos, no representan una predicción)**")
    edited_df = st.data_editor(
        _default_scenarios_df(),
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "Escenario": st.column_config.TextColumn(
                "Escenario",
                help="Nombre descriptivo del escenario condicional.",
                required=True,
            ),
            "Tasa (CLP/USD)": st.column_config.NumberColumn(
                "Tasa (CLP/USD)",
                help="Tipo de cambio hipotético en pesos chilenos por dólar.",
                min_value=1.0,
                max_value=100_000.0,
                step=5.0,
                format="$%.2f",
                required=True,
            ),
        },
        key="scenarios_editor",
    )

    scenarios, row_warnings = _extract_scenarios(edited_df)
    for warning_msg in row_warnings:
        st.warning(warning_msg)

    if not scenarios:
        st.error("Ingresa al menos un escenario con una tasa positiva para calcular la tabla.")
        return

    result = simulate_usd_clp(
        amount_usd=amount_usd,
        reference_rate_clp=reference_rate,
        scenarios=scenarios,
    )

    min_row = min(result.rows, key=lambda r: r.value_clp)
    max_row = max(result.rows, key=lambda r: r.value_clp)

    m1, m2, m3 = st.columns(3)
    m1.metric("Monto simulado", format_usd(result.amount_usd))
    m2.metric(
        f"Valor a referencia ({format_clp(result.reference_rate_clp, decimals=2)} CLP/USD)",
        format_clp(result.reference_value_clp),
    )
    m3.metric(
        "Rango entre escenarios",
        f"{format_clp(min_row.value_clp)} – {format_clp(max_row.value_clp)}",
        delta=f"Brecha: {format_clp(max_row.value_clp - min_row.value_clp)}",
        delta_color="off",
    )

    display_rows = [
        {
            "Escenario": row.label,
            "Tasa (CLP/USD)": format_clp(row.rate_clp_per_usd, decimals=2),
            "Valor equivalente (CLP)": format_clp(row.value_clp),
            "Diferencia vs. referencia (CLP)": format_signed_clp(row.diff_clp),
            "Variación vs. referencia (%)": f"{row.diff_pct:+.2f}%",
        }
        for row in result.rows
    ]
    st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)

    fig = build_scenario_comparison_chart(result)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    with st.expander("Metodología, fórmulas y límites de interpretación", expanded=True):
        st.markdown(
            """
            **Fórmulas reproducibles:**
            - `Valor en CLP = monto_USD × tasa`
            - `Diferencia frente a referencia = monto_USD × (escenario − referencia)`

            **Ejemplo de verificación (sin costos ni intereses):**
            Para `USD 1.000`, tasas de `$1.000`, `$1.025` y `$1.050 CLP/USD` equivalen a
            `$1.000.000`, `$1.025.000` y `$1.050.000 CLP`, respectivamente.

            **Qué es (y qué no es) el dólar observado del BCCh:**
            - La serie `F073.TCO.PRE.Z.D` del Banco Central de Chile corresponde al promedio
              ponderado de transacciones del mercado cambiario formal del día hábil bancario
              anterior.
            - **No** equivale al cierre intradía de la Bolsa Electrónica de Chile (BEC) ni a una
              cotización ejecutable de compra o venta en bancos o casas de cambio.

            **Alcance y límites (Etapa 0):**
            - Esta simulación convierte un monto fijo en USD y **no** incluye intereses,
              amortización, impuestos, spreads cambiarios ni comisiones.
            - Los escenarios mostrados son condicionales e ilustrativos: **no** constituyen un
              pronóstico ni una recomendación financiera o de inversión.
            """
        )

    st.caption(
        "Etapa 0 — Radar de shocks USD/CLP · ¿Qué monto y escenario te gustaría comparar? "
        "Revisa el roadmap metodológico en `docs/roadmap_radar_dolar.md`."
    )


if __name__ == "__main__":
    main()
