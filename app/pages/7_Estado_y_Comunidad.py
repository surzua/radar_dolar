"""Página «Estado y Comunidad» — Etapa 7: Operación, ledger prospectivo y participación."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = APP_DIR.parent
SRC_DIR = ROOT_DIR / "src"
for _path in (SRC_DIR, APP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from components.status import render_forecast_freshness_banner  # noqa: E402
from radar_dolar.news.prospective_ledger import (  # noqa: E402
    DEFAULT_PROSPECTIVE_LEDGER_PATH,
    load_prospective_ledger,
)
from radar_dolar.ops import (  # noqa: E402
    OpsConfig,
    collect_system_health,
    components_health_to_dataframe,
    load_community_impact,
    load_data_corrections,
    load_forecast_ledger,
    load_forecast_ledger_eval,
    load_ops_config,
    load_run_history,
    run_history_to_dataframe,
    summarize_forecast_ledger,
    verify_forecast_ledger_integrity,
)
from radar_dolar.scenarios import format_clp  # noqa: E402

STATUS_LABELS: dict[str, str] = {
    "healthy": "Operativo y vigente",
    "warning": "Operativo con aviso de frescura",
    "stale": "Degradado (datos desactualizados)",
    "missing": "Incompleto (artefactos faltantes)",
}

METHODOLOGY_DOCS: tuple[tuple[str, str, str], ...] = (
    ("Etapas 0–1", "Pipeline de datos BCCh y exógenas", "docs/pipeline_datos.md"),
    ("Etapa 2", "Ficha metodológica del torneo de benchmarks", "docs/metodologia_torneo.md"),
    (
        "Etapa 3",
        "Ficha metodológica de pronósticos probabilísticos y alertas",
        "docs/metodologia_pronostico.md",
    ),
    ("Etapa 4", "Metodología de cronología de eventos", "docs/metodologia_eventos.md"),
    ("Etapa 5", "Metodología LLM y experimento Ablation", "docs/metodologia_llm.md"),
    ("Etapa 6", "Metodología del laboratorio de escenarios", "docs/metodologia_escenarios.md"),
    (
        "Etapa 7",
        "Operación, gobernanza y política de correcciones",
        "docs/operacion_y_gobernanza.md",
    ),
    ("Etapa 7", "Convocatoria abierta, backlog e impacto", "docs/convocatoria_comunidad.md"),
)

REPRODUCIBLE_NOTEBOOKS: tuple[tuple[str, str, str], ...] = (
    (
        "Etapas 1–3",
        "Reproducir torneo de benchmarks, cuantiles y calibración",
        "notebooks/01_reproducir_torneo_y_pronosticos.ipynb",
    ),
    (
        "Etapas 4–5",
        "Corpus de eventos, auditoría humana y ablation LLM",
        "notebooks/02_ablation_noticias_llm.ipynb",
    ),
    (
        "Etapas 6–7",
        "Escenarios condicionales 2D y auditoría del forecast ledger",
        "notebooks/03_escenarios_condicionales_y_auditoria.ipynb",
    ),
)


def _format_ledger_summary_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in summary_df.itertuples(index=False):
        rows.append(
            {
                "Horizonte": f"h = {int(row.horizon_obs)} obs.",
                "Modelo": str(row.model_name),
                "Emitidos": int(row.n_total),
                "Madurados": int(row.n_matured),
                "Pendientes": int(row.n_pending),
                "MAE (CLP)": format_clp(row.mae_clp, decimals=2)
                if pd.notna(row.mae_clp)
                else "pendiente",
                "Pinball prom.": f"{row.mean_pinball_loss:.5f}"
                if pd.notna(row.mean_pinball_loss)
                else "pendiente",
                "Δ Pinball vs. RW": (
                    f"{row.pinball_gain_vs_bench_pct:+.2f}%"
                    if pd.notna(row.pinball_gain_vs_bench_pct)
                    else "pendiente"
                ),
                "Cobertura 80%": (
                    f"{row.coverage_80_pct:.1f}%" if pd.notna(row.coverage_80_pct) else "pendiente"
                ),
                "Ancho prom. (CLP)": format_clp(row.avg_width_clp, decimals=2)
                if pd.notna(row.avg_width_clp)
                else "n/d",
            }
        )
    return pd.DataFrame(rows)


def _render_health_tab(cfg: OpsConfig) -> None:
    snapshot = collect_system_health(root_dir=ROOT_DIR, config=cfg)

    render_forecast_freshness_banner(snapshot.forecast_freshness)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Estado global", STATUS_LABELS.get(snapshot.overall_status, snapshot.overall_status))
    k2.metric(
        "Última fecha válida BCCh",
        snapshot.latest_valid_bcch_date.isoformat() if snapshot.latest_valid_bcch_date else "n/d",
    )
    k3.metric(
        "Pronósticos operativos",
        "Activos" if snapshot.operational_forecasts_enabled else "Desactivados",
    )
    k4.metric(
        "Éxito últimas corridas",
        f"{snapshot.recent_success_rate_pct:.1f}% ({snapshot.recent_runs_count})"
        if snapshot.recent_success_rate_pct is not None
        else "Sin historial",
    )

    st.caption(
        f"Verificado: `{snapshot.checked_at_santiago[:19]}` (`{cfg.timezone}`) · "
        f"Cadencia declarada: {cfg.scheduled_cadence}"
    )

    st.subheader("Semáforo por componente y frescura de datos")
    comp_df = components_health_to_dataframe(snapshot)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Historial de ejecuciones del pipeline operativo")
    runs = load_run_history(ROOT_DIR / cfg.run_history_path)
    if runs:
        runs_df = run_history_to_dataframe(runs)
        st.dataframe(runs_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Aún no existen corridas registradas en `artifacts/ops/run_history.jsonl`. "
            "Ejecuta `uv run python scripts/run_ops_pipeline.py` para registrar la primera corrida."
        )

    st.subheader("Registro público de correcciones de datos")
    corrections = load_data_corrections(ROOT_DIR / cfg.data_corrections_path)
    if corrections:
        corr_rows = [
            {
                "ID": c.correction_id,
                "Fecha UTC": c.reported_at_utc.isoformat()[:19],
                "Fuente afectada": c.affected_source,
                "Fechas afectadas": c.affected_dates,
                "Motivo": c.reason,
                "Acción": c.action_taken,
                "Impacto en artefactos": c.impact_on_published_artifacts,
                "Responsable": c.resolved_by,
            }
            for c in corrections
        ]
        st.dataframe(pd.DataFrame(corr_rows), use_container_width=True, hide_index=True)
    else:
        st.success(
            "Sin correcciones retroactivas de datos registradas a la fecha. "
            "Cualquier revisión o anomalía detectada en el BCCh o en fuentes de eventos se "
            "documentará públicamente aquí y en `artifacts/ops/data_corrections.jsonl` "
            "(nunca mediante sobrescritura silenciosa)."
        )


def _render_ledger_tab(cfg: OpsConfig) -> None:
    st.subheader("Registro prospectivo inmutable de pronósticos emitidos (SHA-256)")
    st.markdown(
        "Cada pronóstico emitido se congela de forma **append-only** antes de que madure el "
        "horizonte (`1`, `5` o `20` observaciones hábiles) y nunca se recalcula retroactivamente. "
        "Cuando el Banco Central publica la observación objetivo, el sistema evalúa el error real "
        "y la cobertura del intervalo del 80%."
    )

    ledger_path = ROOT_DIR / cfg.forecast_ledger_path
    eval_path = ROOT_DIR / cfg.forecast_ledger_eval_path
    entries = load_forecast_ledger(ledger_path)
    integrity = verify_forecast_ledger_integrity(entries)
    eval_df = load_forecast_ledger_eval(eval_path)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pronósticos congelados", str(integrity["total_entries"]))
    matured_n = (
        int((eval_df["status"] == "madurado_prospectivo").sum())
        if not eval_df.empty and "status" in eval_df.columns
        else 0
    )
    pending_n = max(0, len(entries) - matured_n)
    m2.metric("Madurados y evaluados", str(matured_n))
    m3.metric("Pendientes de maduración", str(pending_n))
    m4.metric(
        "Integridad SHA-256",
        "Verificada (100%)" if integrity["is_intact"] else "Revisar anomalías",
    )

    if not integrity["is_intact"]:
        st.error(
            f"Se detectaron anomalías de integridad en el ledger: "
            f"hashes inválidos={integrity['invalid_hashes']}, "
            f"claves duplicadas={integrity['duplicate_keys']}."
        )

    if eval_df.empty:
        st.info(
            "El registro prospectivo de pronósticos aún no contiene entradas evaluadas. "
            "Ejecuta `uv run python scripts/run_ops_pipeline.py --skip-ingestion --skip-models` "
            "para congelar la emisión vigente."
        )
    else:
        st.markdown("#### Métricas prospectivas acumuladas frente al benchmark")
        summary_df = summarize_forecast_ledger(eval_df)
        st.dataframe(
            _format_ledger_summary_table(summary_df),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Explorador auditable de emisiones selladas")
        f1, f2, f3 = st.columns(3)
        with f1:
            statuses = ["Todos", "madurado_prospectivo", "pendiente_maduracion"]
            sel_status = st.selectbox("Estado", options=statuses, key="ledger_status_filter")
        with f2:
            horizons = ["Todos"] + [str(h) for h in sorted(eval_df["horizon_obs"].unique())]
            sel_h = st.selectbox("Horizonte (obs.)", options=horizons, key="ledger_h_filter")
        with f3:
            models = ["Todos"] + sorted(eval_df["model_name"].unique().tolist())
            sel_model = st.selectbox("Modelo", options=models, key="ledger_model_filter")

        filtered = eval_df.copy()
        if sel_status != "Todos":
            filtered = filtered.loc[filtered["status"] == sel_status]
        if sel_h != "Todos":
            filtered = filtered.loc[filtered["horizon_obs"] == int(sel_h)]
        if sel_model != "Todos":
            filtered = filtered.loc[filtered["model_name"] == sel_model]

        display_rows = [
            {
                "Corte": str(r.cutoff_date),
                "h": int(r.horizon_obs),
                "Modelo": str(r.model_name),
                "Ref. (CLP)": format_clp(r.reference_price_clp, decimals=2),
                "q10 / q50 / q90 (CLP)": (
                    f"{format_clp(r.pred_price_q10, decimals=1)} / "
                    f"{format_clp(r.pred_price_q50, decimals=1)} / "
                    f"{format_clp(r.pred_price_q90, decimals=1)}"
                ),
                "Estado": "Madurado" if r.status == "madurado_prospectivo" else "Pendiente",
                "Obs. real (CLP)": (
                    format_clp(r.actual_price_clp, decimals=2)
                    if pd.notna(r.actual_price_clp)
                    else "—"
                ),
                "Error |CLP|": (
                    format_clp(r.abs_error_clp, decimals=2) if pd.notna(r.abs_error_clp) else "—"
                ),
                "En banda 80%": (
                    "Sí" if r.covered_80 is True else ("No" if r.covered_80 is False else "—")
                ),
                "SHA-256": str(r.record_sha256)[:12],
            }
            for r in filtered.itertuples(index=False)
        ]
        st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Descargar evaluación del ledger (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="radar_dolar_forecast_ledger_eval.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            if ledger_path.exists():
                st.download_button(
                    "Descargar ledger sellado original (JSONL)",
                    data=ledger_path.read_bytes(),
                    file_name="forecast_ledger.jsonl",
                    mime="application/x-ndjson",
                    use_container_width=True,
                )

    st.divider()
    ext_entries = load_prospective_ledger(ROOT_DIR / DEFAULT_PROSPECTIVE_LEDGER_PATH)
    st.markdown(
        f"**Registro prospectivo de extracciones LLM (Etapa 5):** `{len(ext_entries)}` "
        "extracciones congeladas con SHA-256 en "
        "`artifacts/prospective_ledger/frozen_extractions.jsonl`. "
        "Puedes auditar su evolución en la página **Noticias LLM**."
    )


def _render_governance_tab(cfg: OpsConfig) -> None:
    st.subheader("Responsable, cadencia y gobernanza operativa")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(
            f"- **Responsable del mantenimiento:** {cfg.maintainer_name} "
            f"(`{cfg.maintainer_handle}`)\n"
            f"- **Repositorio público:** {cfg.repository_url}\n"
            f"- **Cadencia sostenible:** {cfg.scheduled_cadence}\n"
            f"- **Revisión mensual:** {cfg.monthly_review_schedule}\n"
            f"- **Alertas internas:** {cfg.alert_channel}"
        )
    with g2:
        st.markdown(
            "- **Política de degradación:** si la última fecha válida supera "
            f"`{cfg.max_forecast_age_business_days}` días hábiles, se desactivan "
            "automáticamente los pronósticos operativos vigentes en **Pronóstico**.\n"
            "- **Política de corrección de datos:** sin sobrescritura silenciosa; toda corrección "
            "o cuarentena se registra en `artifacts/ops/data_corrections.jsonl`.\n"
            "- **Resiliencia:** respaldo a snapshots validados, modo manual en simulador y ruta "
            "estática documentada si el hosting gratuito supera límites."
        )

    st.subheader("Fichas metodológicas y notebooks reproducibles")
    doc_rows = [
        {
            "Etapa": stage,
            "Documento": title,
            "Ruta en repositorio": f"`{rel_path}`",
            "Enlace GitHub": f"{cfg.repository_url}/blob/main/{rel_path}",
        }
        for stage, title, rel_path in METHODOLOGY_DOCS
    ]
    st.dataframe(
        pd.DataFrame(doc_rows),
        use_container_width=True,
        hide_index=True,
        column_config={"Enlace GitHub": st.column_config.LinkColumn("Ver en GitHub")},
    )

    nb_rows = [
        {
            "Etapas": stage,
            "Notebook reproducible (funciona offline con artefactos del repo)": title,
            "Ruta": f"`{rel_path}`",
            "Enlace GitHub": f"{cfg.repository_url}/blob/main/{rel_path}",
        }
        for stage, title, rel_path in REPRODUCIBLE_NOTEBOOKS
    ]
    st.dataframe(
        pd.DataFrame(nb_rows),
        use_container_width=True,
        hide_index=True,
        column_config={"Enlace GitHub": st.column_config.LinkColumn("Abrir notebook")},
    )

    st.subheader("Historial de versiones (CHANGELOG)")
    changelog_path = ROOT_DIR / "CHANGELOG.md"
    if changelog_path.exists():
        with st.expander("Ver historial completo de releases (v0.1.0 → v0.7.0)", expanded=True):
            st.markdown(changelog_path.read_text(encoding="utf-8"))
    else:
        st.info("No se encontró `CHANGELOG.md` en la raíz del repositorio.")


def _render_community_tab(cfg: OpsConfig) -> None:
    st.subheader("Convocatoria abierta de investigación y comunidad")
    st.info(
        "### Pregunta central de la convocatoria\n"
        "**«¿Mejoran las noticias la predicción del USD/CLP frente a datos de mercado?»**\n\n"
        "Invitamos a la comunidad de data science, economía, periodismo de datos y estudiantes a "
        "proponer variables, fuentes abiertas verificables, modelos o auditorías que se evalúen "
        "bajo las **mismas reglas cronológicas** (disponibilidad `available_at` al corte `18:00` "
        "`America/Santiago`, embargo de `h` observaciones y reporte obligatorio de resultados "
        "negativos)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.link_button(
        "Participar en la convocatoria",
        f"{cfg.repository_url}/issues/new?template=community_challenge.yml",
        use_container_width=True,
    )
    c2.link_button(
        "Proponer feature o modelo",
        f"{cfg.repository_url}/issues/new?template=feature_or_model_proposal.yml",
        use_container_width=True,
    )
    c3.link_button(
        "Reportar corrección de datos",
        f"{cfg.repository_url}/issues/new?template=data_correction.yml",
        use_container_width=True,
    )
    c4.link_button(
        "Reportar error (bug)",
        f"{cfg.repository_url}/issues/new?template=bug_report.yml",
        use_container_width=True,
    )

    st.markdown("#### Cómo reproducir el proyecto localmente en 3 pasos")
    st.code(
        "git clone https://github.com/surzua/radar_dolar.git\n"
        "cd radar_dolar\n"
        "uv sync\n"
        "uv run pytest\n"
        "uv run streamlit run app/Home.py",
        language="bash",
    )

    st.divider()
    st.subheader("Medición de impacto ética y aprendizajes publicados")
    impact = load_community_impact(ROOT_DIR / cfg.community_impact_path)
    st.caption(
        f"**{impact.cycle_name}** · Actualizado: `{impact.updated_at_date.isoformat()}` · "
        f"{impact.telemetry_policy}"
    )

    i1, i2, i3 = st.columns(3)
    i1.metric(
        "Entrevistas cualitativas",
        f"{impact.interviews_completed} / {impact.interviews_target}",
    )
    i2.metric(
        "Personas probando el simulador",
        f"{impact.simulator_testers_completed} / {impact.simulator_testers_target}",
    )
    i3.metric(
        "Contribuciones técnicas",
        f"{impact.technical_contributions_completed} / {impact.technical_contributions_target}",
    )

    if impact.published_learnings:
        st.markdown("#### Bitácora de aprendizajes (incluyendo resultados negativos)")
        learn_rows = [
            {
                "Fecha": note.date_published.isoformat(),
                "Etapa": note.stage,
                "Tipo": note.finding_type.capitalize(),
                "Aprendizaje publicado": note.summary,
                "Documento": note.reference_doc or "—",
            }
            for note in impact.published_learnings
        ]
        st.dataframe(pd.DataFrame(learn_rows), use_container_width=True, hide_index=True)

    st.markdown(
        f"Ver bases completas, reglas de reproducibilidad y backlog público en "
        f"[docs/convocatoria_comunidad.md]({cfg.repository_url}/blob/main/docs/convocatoria_comunidad.md)."
    )


def main() -> None:
    st.set_page_config(
        page_title="Estado y Comunidad — Radar de shocks USD/CLP",
        page_icon="🛰️",
        layout="wide",
    )

    st.title("Estado operativo, registro prospectivo y comunidad")
    st.markdown(
        "Tablero público de **frescura de datos, trazabilidad de pronósticos emitidos, "
        "gobernanza y convocatoria abierta** (Etapa 7). Permite verificar de forma independiente "
        "la antigüedad de cada fuente, auditar pronósticos congelados con SHA-256 y participar en "
        "el desarrollo reproducible."
    )

    cfg = load_ops_config(ROOT_DIR / "configs" / "ops_v1.toml")

    tab_health, tab_ledger, tab_gov, tab_comm = st.tabs(
        [
            "1. Estado y frescura",
            "2. Registro prospectivo (Ledger)",
            "3. Versiones y gobernanza",
            "4. Convocatoria y comunidad",
        ]
    )

    with tab_health:
        _render_health_tab(cfg)
    with tab_ledger:
        _render_ledger_tab(cfg)
    with tab_gov:
        _render_governance_tab(cfg)
    with tab_comm:
        _render_community_tab(cfg)


if __name__ == "__main__":
    main()
