"""Página «Torneo» — Etapa 2: Benchmarks y evaluación temporal transparente."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = APP_DIR.parent / "src"
for _path in (SRC_DIR, APP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from components.charts import (  # noqa: E402
    build_subperiod_coverage_chart,
    build_subperiod_mae_chart,
    build_tournament_backtest_chart,
)
from components.credentials import resolve_bcch_credentials  # noqa: E402
from radar_dolar.config import DEFAULT_SETTINGS  # noqa: E402
from radar_dolar.evaluation import load_tournament_config  # noqa: E402
from radar_dolar.ingestion import BCChCredentials  # noqa: E402
from radar_dolar.pipelines import (  # noqa: E402
    TournamentLoadOutcome,
    get_tournament_with_fallback,
)
from radar_dolar.scenarios import format_clp  # noqa: E402

SPLIT_LABELS: dict[str, str] = {
    "development": "Desarrollo (≤ 2024)",
    "holdout": "Periodo final / Holdout (2025+, sin tuning)",
}


@st.cache_data(ttl=3600, show_spinner="Ejecutando torneo retrospectivo de benchmarks...")
def _load_tournament_outcome(
    token: str | None,
    user: str | None,
    password: str | None,
) -> TournamentLoadOutcome:
    creds = BCChCredentials(token=token, user=user, password=password)
    cfg = load_tournament_config()
    return get_tournament_with_fallback(
        credentials=creds,
        config=cfg,
        timezone=DEFAULT_SETTINGS.timezone,
        cutoff_hour=DEFAULT_SETTINGS.cutoff_hour,
    )


def _format_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "Modelo": row.model_name,
            "N obs.": int(row.n_obs),
            "MAE (CLP)": format_clp(row.mae_clp, decimals=2),
            "Mediana |err| (CLP)": format_clp(row.median_ae_clp, decimals=2),
            "MAE retorno (%)": f"{row.mae_return_pct:.2f}%",
            "Pinball q10": f"{row.pinball_q10:.5f}",
            "Pinball q50": f"{row.pinball_q50:.5f}",
            "Pinball q90": f"{row.pinball_q90:.5f}",
            "Pinball prom.": f"{row.mean_pinball_loss:.5f}",
            "Cobertura 80%": f"{row.coverage_80_pct:.1f}%",
            "Ancho prom. (CLP)": format_clp(row.avg_width_clp, decimals=2),
            "Ancho prom. (%)": f"{row.avg_width_pct:.2f}%",
        }
        for row in df.sort_values("mean_pinball_loss").itertuples(index=False)
    ]
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(
        page_title="Torneo — Radar de shocks USD/CLP",
        page_icon="🏆",
        layout="wide",
    )

    st.title("Torneo retrospectivo de benchmarks")
    st.markdown(
        "Evaluación cronológica y reproducible de **modelos de referencia simples** antes de "
        "introducir machine learning. Todo modelo futuro deberá compararse en estos mismos cortes "
        "y contra estas mismas métricas."
    )

    creds = resolve_bcch_credentials()
    h_col, btn_col = st.columns([5, 1])
    with btn_col:
        if st.button("Recalcular torneo", use_container_width=True):
            _load_tournament_outcome.clear()
    with h_col:
        st.subheader("1. Estado de la corrida y protocolo de partición")

    outcome = _load_tournament_outcome(creds.token, creds.user, creds.password)
    manifest = outcome.manifest

    if outcome.mode == "live":
        st.success(f"**Torneo actualizado (BCCh en vivo)** — {outcome.message}")
    elif outcome.mode == "precomputed":
        st.success(f"**Torneo vigente (artefactos precalculados)** — {outcome.message}")
    elif outcome.mode == "cached_fallback":
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.warning(f"**Torneo desde respaldo local (desactualizado)** — {outcome.message}{detail}")
    else:
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.info(f"**Torneo no disponible** — {outcome.message}{detail}")
        return

    assert outcome.predictions_df is not None
    assert outcome.metrics_overall_df is not None
    assert outcome.metrics_by_year_df is not None

    cfg_meta = manifest.get("config", {})
    embargo_meta = manifest.get("embargo_counts", {})
    c1, c2, c3 = st.columns(3)
    with c1:
        st.caption("Configuración y versión de datos")
        st.markdown(
            f"Torneo: `{manifest.get('tournament_id', 'tournament_v1')}`  \n"
            f"Datos: `{manifest.get('data_version', 'n/d')}` · "
            f"Ventana móvil: `{cfg_meta.get('rolling_window_obs', 252)}` obs."
        )
    with c2:
        st.caption("Partición cronológica y embargo")
        dev_end = cfg_meta.get("development_end_date", "2024-12-31")
        emb_text = ", ".join(f"h={k}: {v}" for k, v in embargo_meta.items())
        st.markdown(
            f"Desarrollo: `target_date <= {dev_end}`  \n"
            f"Embargo excluido (obs.): `{emb_text or 'n/d'}`"
        )
    with c3:
        st.caption("Generación del reporte")
        st.markdown(
            f"Santiago: `{str(manifest.get('generated_at_santiago', 'n/d'))[:19]}`  \n"
            f"Pronósticos maduros: `{manifest.get('matured_predictions', 0):,}`".replace(",", ".")
        )

    st.divider()
    st.subheader("2. Tabla de métricas comparativas")

    available_splits = [
        split
        for split in ("development", "holdout")
        if split in set(outcome.metrics_overall_df["split"].unique())
    ]
    available_horizons = sorted(
        int(h) for h in outcome.metrics_overall_df["horizon_obs"].unique().tolist()
    )

    f1, f2 = st.columns(2)
    with f1:
        selected_split = st.selectbox(
            "Partición temporal",
            options=available_splits,
            format_func=lambda key: SPLIT_LABELS.get(key, key),
        )
    with f2:
        selected_horizon = st.selectbox(
            "Horizonte (observaciones hábiles de la serie)",
            options=available_horizons,
            format_func=lambda h: f"h = {h} observación" if h == 1 else f"h = {h} observaciones",
        )

    if selected_split == "holdout":
        st.info(
            "**Periodo final cronológico (Holdout):** reservado exclusivamente para evaluación "
            "final sin ajustar hiperparámetros ni reglas sobre este periodo."
        )

    filtered_metrics = outcome.metrics_overall_df.loc[
        (outcome.metrics_overall_df["split"] == selected_split)
        & (outcome.metrics_overall_df["horizon_obs"] == selected_horizon)
    ]

    if filtered_metrics.empty:
        st.warning("No hay observaciones maduras para la combinación seleccionada.")
        return

    st.dataframe(
        _format_metrics_table(filtered_metrics),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "La cobertura aislada no premia intervalos útiles: revisa siempre **Cobertura 80%** "
        "junto a **Ancho prom. (CLP / %)** y **Pinball prom.** (menor es mejor). "
        "Para `h = 5` y `h = 20`, las ventanas consecutivas se solapan: no asumir independencia "
        "estadística entre errores contiguos."
    )

    st.divider()
    st.subheader("3. Curvas históricas: pronóstico vs. observado")

    matured_subset = outcome.predictions_df.loc[
        outcome.predictions_df["is_matured"]
        & (outcome.predictions_df["split"] == selected_split)
        & (outcome.predictions_df["horizon_obs"] == selected_horizon)
    ].copy()

    model_options = sorted(matured_subset["model_name"].unique().tolist())
    selected_model_name = st.selectbox("Modelo a inspeccionar en curva", options=model_options)
    model_subset = matured_subset.loc[matured_subset["model_name"] == selected_model_name]

    st.plotly_chart(
        build_tournament_backtest_chart(
            model_subset,
            model_name=selected_model_name,
            horizon_obs=selected_horizon,
            split_label=SPLIT_LABELS.get(selected_split, selected_split),
        ),
        use_container_width=True,
    )

    st.divider()
    st.subheader("4. Estabilidad por subperiodo (año calendario)")
    sub_df = outcome.metrics_by_year_df.loc[
        (outcome.metrics_by_year_df["split"] == selected_split)
        & (outcome.metrics_by_year_df["horizon_obs"] == selected_horizon)
    ]

    if not sub_df.empty:
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(
                build_subperiod_mae_chart(sub_df, horizon_obs=selected_horizon),
                use_container_width=True,
            )
        with g2:
            st.plotly_chart(
                build_subperiod_coverage_chart(sub_df, horizon_obs=selected_horizon),
                use_container_width=True,
            )

    st.divider()
    st.subheader("5. Reproducibilidad y descarga de resultados")
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Descargar tabla completa de métricas (CSV)",
            data=outcome.metrics_overall_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{manifest.get('tournament_id', 'tournament_v1')}_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label=f"Descargar pronósticos filtrados ({len(model_subset)} filas, CSV)",
            data=model_subset.to_csv(index=False).encode("utf-8"),
            file_name=(
                f"{manifest.get('tournament_id', 'tournament_v1')}_"
                f"{selected_split}_h{selected_horizon}.csv"
            ),
            mime="text/csv",
            use_container_width=True,
        )

    with st.expander("Ficha metodológica del Torneo v1", expanded=False):
        st.markdown(
            """
            - **Objetivo:** retorno logarítmico `r[t, h] = log(P[t + h] / P[t])` para horizontes
              `h ∈ {1, 5, 20}` observaciones hábiles de la serie `F073.TCO.PRE.Z.D`.
            - **Traducción a niveles CLP:** cada cuantil de retorno `q` se proyecta como
              `P[t] * exp(q)`.
            - **Modelos de referencia (benchmarks):**
              1. *Nivel sin cambio (RW + bandas empíricas):* retorno puntual `0` (`P[t+h] = P[t]`) y
                 bandas `[q10, q90]` empíricas de los últimos 252 retornos ya madurados, centradas
                 en 0.
              2. *Mediana móvil + cuantiles empíricos:* cuantiles `0,10 / 0,50 / 0,90` empíricos de
                 los últimos 252 retornos ya madurados al corte `t`.
            - **Regla anti-filtración:** en el corte `t`, solo se usan retornos `r[s, h]` que ya
              maduraron (`s + h <= t`).
            - **Embargo:** los `h` cortes cuya ventana de evaluación cruza el límite entre
              desarrollo (`<= 2024-12-31`) y periodo final (`2025+`) se excluyen de ambas
              métricas para evitar solapamiento de etiquetas.
            - **Interpretación:** estos resultados son de investigación y evaluación estadística;
              no constituyen asesoría ni recomendaciones de inversión.
            """
        )


if __name__ == "__main__":
    main()
