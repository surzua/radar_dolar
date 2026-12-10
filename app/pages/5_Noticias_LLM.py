"""Página «¿Aportan las noticias?» — Etapa 5: LLM como extractor y experimento Ablation."""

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
    build_ablation_delta_chart,
    build_audit_confidence_chart,
)
from components.credentials import (  # noqa: E402
    resolve_bcch_credentials,
    resolve_llm_settings,
)
from radar_dolar.config import DEFAULT_SETTINGS  # noqa: E402
from radar_dolar.evaluation import load_ablation_config  # noqa: E402
from radar_dolar.ingestion import BCChCredentials  # noqa: E402
from radar_dolar.news import (  # noqa: E402
    DIRECTION_LABELS,
    HORIZON_LABELS,
    REVIEW_STATUS_LABELS,
    TOPIC_LABELS,
    LLMSettings,
)
from radar_dolar.pipelines import (  # noqa: E402
    AblationLoadOutcome,
    get_ablation_with_fallback,
)
from radar_dolar.scenarios import format_clp  # noqa: E402

SPLIT_LABELS: dict[str, str] = {
    "development": "Desarrollo (≤ 2024)",
    "holdout": "Periodo final / Holdout (2025+, sin tuning)",
}

VERDICT_LABELS: dict[str, str] = {
    "mejora_significativa_ic95": "Mejora con IC 95% (Δ < 0)",
    "empeora_significativamente_ic95": "Empeora con IC 95% (Δ > 0)",
    "sin_diferencia_concluyente": "Sin diferencia concluyente (IC 95% cruza 0)",
    "sin_datos_suficientes": "Datos insuficientes",
}


@st.cache_data(ttl=3600, show_spinner="Cargando experimento Ablation (Etapa 5)...")
def _load_ablation_outcome(
    token: str | None,
    user: str | None,
    password: str | None,
    llm_backend: str,
    gemini_api_key: str | None,
    gemini_model: str,
    llm_api_key: str | None,
    llm_base_url: str,
    llm_model: str,
    force_recompute: bool = False,
) -> AblationLoadOutcome:
    creds = BCChCredentials(token=token, user=user, password=password)
    llm_cfg = LLMSettings(
        backend=llm_backend,  # type: ignore[arg-type]
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
    )
    cfg = load_ablation_config()
    return get_ablation_with_fallback(
        credentials=creds,
        config=cfg,
        backend="auto",
        llm_settings=llm_cfg,
        timezone=DEFAULT_SETTINGS.timezone,
        cutoff_hour=DEFAULT_SETTINGS.cutoff_hour,
        force_recompute=force_recompute,
        allow_live_retrain=force_recompute,
    )


def main() -> None:
    st.set_page_config(
        page_title="¿Aportan las noticias? — Radar de shocks USD/CLP",
        page_icon="🧪",
        layout="wide",
    )

    st.title("¿Aportan las noticias? — Extractor estructurado y Ablation")
    st.markdown(
        "Experimento reproducible que evalúa si incorporar **fichas estructuradas de eventos** "
        "mejora el desempeño fuera de muestra frente a **solo variables financieras** y frente "
        "a los **benchmarks simples**, en los mismos cortes cronológicos y con el mismo embargo "
        "que las Etapas 2 y 3."
    )

    creds = resolve_bcch_credentials()
    llm_settings = resolve_llm_settings()
    h_col, btn_col = st.columns([5, 1])
    recompute = False
    with btn_col:
        if st.button("Recalcular ablation", use_container_width=True):
            _load_ablation_outcome.clear()
            recompute = True
    with h_col:
        st.subheader("1. Trazabilidad de versiones, coste y advertencia retrospectiva")

    outcome = _load_ablation_outcome(
        creds.token,
        creds.user,
        creds.password,
        llm_settings.backend,
        llm_settings.gemini_api_key,
        llm_settings.gemini_model,
        llm_settings.llm_api_key,
        llm_settings.llm_base_url,
        llm_settings.llm_model,
        recompute,
    )
    if outcome.artifacts is None:
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.info(f"**Experimento no disponible** — {outcome.message}{detail}")
        return

    art = outcome.artifacts
    man = art.manifest
    ext_meta = man.get("extraction", {})
    aud_meta = man.get("audit", {})
    prosp_meta = man.get("prospective_ledger", {})

    if outcome.mode in ("live", "precomputed"):
        badge = (
            "Artefactos precalculados vigentes"
            if outcome.mode == "precomputed"
            else "Experimento ejecutado en vivo"
        )
        st.success(f"**{badge}** — {outcome.message}")
    else:
        st.warning(f"**Respaldo local** — {outcome.message}")

    # Advertencia obligatoria sobre conocimiento posterior (Sección 9 del roadmap)
    st.warning(man.get("retrospective_warning", ""))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Modelo extractor activo", str(ext_meta.get("model_version", "n/d")))
    m2.metric(
        "Prompt congelado",
        f"{ext_meta.get('prompt_version', 'n/d')} ({str(ext_meta.get('prompt_sha256', ''))[:8]})",
    )
    m3.metric(
        "Tasa de extracción válida",
        f"{float(ext_meta.get('extraction_rate_pct', 0.0)):.1f}% "
        f"({ext_meta.get('succeeded', 0)}/{ext_meta.get('total_attempted', 0)})",
    )
    m4.metric("Coste estimado del lote", f"${float(ext_meta.get('total_cost_usd', 0.0)):.4f} USD")

    st.caption(
        f"Backend del artefacto: `{ext_meta.get('backend_name', 'n/d')}` · "
        f"Backend detectado en este entorno: `{llm_settings.backend}` "
        f"(`{llm_settings.active_model_label}`) · "
        f"Bloqueados por licencia terceros: `{ext_meta.get('skipped_license', 0)}` · "
        f"Fallos de validación/red: `{ext_meta.get('failed', 0)}` · "
        f"Tokens in/out: `{ext_meta.get('total_input_tokens', 0)} / "
        f"{ext_meta.get('total_output_tokens', 0)}` · "
        f"Última serie: `{man.get('latest_series_date', 'n/d')}`"
    )

    st.divider()
    st.subheader("2. Experimento Ablation: Baseline vs. Financieras vs. Financieras + Texto")

    available_splits = [
        s
        for s in ("development", "holdout")
        if not art.ablation_comparison_df.empty
        and s in set(art.ablation_comparison_df["split"].unique())
    ]
    if not available_splits:
        st.warning("No hay observaciones maduras para el experimento Ablation.")
        return

    selected_split = st.selectbox(
        "Partición cronológica a inspeccionar",
        options=available_splits,
        format_func=lambda k: SPLIT_LABELS.get(k, k),
    )
    if selected_split == "holdout":
        st.info(
            "**Periodo final (Holdout 2025+):** evaluado sin tuning de hiperparámetros ni "
            "ajuste de prompts sobre este tramo."
        )

    comp_sub = art.ablation_comparison_df.loc[
        art.ablation_comparison_df["split"] == selected_split
    ].sort_values("horizon_obs")

    # Conclusión explícita (tanto si mejora como si no)
    if not comp_sub.empty:
        wins = int((comp_sub["verdict_vs_financial"] == "mejora_significativa_ic95").sum())
        losses = int((comp_sub["verdict_vs_financial"] == "empeora_significativamente_ic95").sum())
        total_h = len(comp_sub)
        if wins > 0 and losses == 0:
            st.success(
                f"**Conclusión explícita ({SPLIT_LABELS.get(selected_split)}):** "
                f"agregar variables textuales redujo significativamente la pérdida pinball en "
                f"**{wins} de {total_h}** horizontes frente a solo variables financieras (IC 95% "
                "por block bootstrap). Revisar igualmente la comparación contra el benchmark RW."
            )
        else:
            st.info(
                f"**Conclusión explícita ({SPLIT_LABELS.get(selected_split)}):** "
                f"con el corpus y extractor actuales (`{ext_meta.get('model_version')}`), "
                f"**no se observa mejora estadísticamente concluyente al agregar texto** "
                f"(mejoras IC 95%: **{wins}/{total_h}**, "
                f"deterioros IC 95%: **{losses}/{total_h}**). "
                "Conforme a los principios del proyecto, este resultado neutro/negativo se publica "
                "abiertamente junto a su incertidumbre y cantidad de eventos."
            )

        st.plotly_chart(
            build_ablation_delta_chart(
                comp_sub,
                split_label=SPLIT_LABELS.get(selected_split, selected_split),
            ),
            use_container_width=True,
        )

        comp_display = pd.DataFrame(
            [
                {
                    "Horizonte": f"h = {int(r.horizon_obs)} obs.",
                    "N cortes": int(r.n_obs),
                    "Eventos en partición": int(r.n_events_in_split),
                    "% cortes con evento (20 obs.)": f"{r.pct_cutoffs_with_event_20d:.1f}%",
                    "Pinball Baseline RW": f"{r.pinball_baseline_rw:.5f}",
                    "Pinball Financieras": f"{r.pinball_financial_only:.5f}",
                    "Pinball Fin. + Texto": f"{r.pinball_financial_plus_text:.5f}",
                    "Δ vs. Financieras": f"{r.delta_pinball_vs_financial:+.6f}",
                    "IC 95% (block bootstrap)": (
                        f"[{r.ci95_low_vs_financial:+.6f}, {r.ci95_high_vs_financial:+.6f}]"
                    ),
                    "Veredicto vs. Financieras": VERDICT_LABELS.get(
                        str(r.verdict_vs_financial), str(r.verdict_vs_financial)
                    ),
                }
                for r in comp_sub.itertuples(index=False)
            ]
        )
        st.dataframe(comp_display, use_container_width=True, hide_index=True)

    # Tabla completa por brazo (MAE, cobertura, ancho)
    metrics_sub = art.metrics_overall_df.loc[art.metrics_overall_df["split"] == selected_split]
    if not metrics_sub.empty:
        with st.expander(
            "Detalle completo por modelo, horizonte, cobertura y ancho", expanded=False
        ):
            m_display = pd.DataFrame(
                [
                    {
                        "Horizonte": f"h = {int(r.horizon_obs)}",
                        "Brazo": str(r.arm),
                        "Modelo": str(r.model_name),
                        "N obs.": int(r.n_obs),
                        "MAE (CLP)": format_clp(r.mae_clp, decimals=2),
                        "Pinball prom.": f"{r.mean_pinball_loss:.5f}",
                        "Cobertura 80%": f"{r.coverage_80_pct:.1f}%",
                        "Ancho prom. (CLP)": format_clp(r.avg_width_clp, decimals=2),
                    }
                    for r in metrics_sub.sort_values(
                        ["horizon_obs", "mean_pinball_loss"]
                    ).itertuples(index=False)
                ]
            )
            st.dataframe(m_display, use_container_width=True, hide_index=True)

    # Ablation de alertas de shock (|r_5d| > 2%)
    shock_sub = (
        art.shock_metrics_df.loc[art.shock_metrics_df["split"] == selected_split]
        if not art.shock_metrics_df.empty
        else pd.DataFrame()
    )
    shock_comp_sub = (
        art.shock_comparison_df.loc[art.shock_comparison_df["split"] == selected_split]
        if not art.shock_comparison_df.empty
        else pd.DataFrame()
    )
    if not shock_sub.empty:
        st.markdown("**Ablation en alertas de movimiento fuerte (`|retorno a 5 obs.| > 2,0%`)**")
        s_rows = [
            {
                "Brazo": str(r.arm),
                "Modelo": str(r.model_name),
                "N obs.": int(r.n_obs),
                "Brier": f"{r.brier_score:.4f}",
                "BSS vs. benchmark": (
                    f"{r.brier_skill_score * 100:+.2f}%" if pd.notna(r.brier_skill_score) else "n/d"
                ),
                "ECE": f"{r.ece:.4f}" if pd.notna(r.ece) else "n/d",
                "Precisión": f"{r.precision * 100:.1f}%",
                "Recobrado": f"{r.recall * 100:.1f}%",
                "F1": f"{r.f1:.3f}",
            }
            for r in shock_sub.sort_values("brier_score").itertuples(index=False)
        ]
        st.dataframe(pd.DataFrame(s_rows), use_container_width=True, hide_index=True)
        if not shock_comp_sub.empty:
            sc = shock_comp_sub.iloc[0]
            st.caption(
                f"Δ Brier (Financieras+Texto − Financieras): "
                f"`{sc['delta_brier_vs_financial']:+.5f}` · "
                f"IC 95% block bootstrap: `[{sc['ci95_low']:+.5f}, {sc['ci95_high']:+.5f}]` · "
                f"Veredicto: **{VERDICT_LABELS.get(str(sc['verdict_vs_financial']), '')}**."
            )

    st.divider()
    st.subheader("3. Auditoría humana estratificada y calibración de confianza verbal")

    if int(aud_meta.get("n_audited", 0)) > 0:
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Muestra auditada (estratificada)", int(aud_meta["n_audited"]))
        a2.metric(
            "Concordancia tema",
            f"{aud_meta['topic_agreement_pct']:.1f}%",
            delta=f"Cohen κ = {aud_meta['topic_cohens_kappa']:.3f}",
            delta_color="off",
        )
        a3.metric(
            "Concordancia dirección",
            f"{aud_meta['direction_agreement_pct']:.1f}%",
            delta=f"Cohen κ = {aud_meta['direction_cohens_kappa']:.3f}",
            delta_color="off",
        )
        a4.metric(
            "Exactitud fechas / Casos ambiguos",
            f"{aud_meta['date_accuracy_pct']:.1f}%",
            delta=f"{aud_meta['ambiguous_cases_count']} casos ambiguos revisados",
            delta_color="off",
        )

        if not art.audit_confidence_df.empty:
            st.plotly_chart(
                build_audit_confidence_chart(art.audit_confidence_df),
                use_container_width=True,
            )

        if not art.audit_detail_df.empty:
            with st.expander(
                "Ejemplos auditados y casos ambiguos con enlace a fuente", expanded=False
            ):
                aud_table = pd.DataFrame(
                    [
                        {
                            "Publicado": str(r.published_at)[:10],
                            "Tema extractor": TOPIC_LABELS.get(str(r.topic), str(r.topic)),
                            "Tema humano": TOPIC_LABELS.get(str(r.human_topic), str(r.human_topic)),
                            "Dir. extractor": DIRECTION_LABELS.get(
                                str(r.direction_hypothesis), str(r.direction_hypothesis)
                            ),
                            "Dir. humano": DIRECTION_LABELS.get(
                                str(r.human_direction_hypothesis), str(r.human_direction_hypothesis)
                            ),
                            "Conf. verbal": f"{float(r.confidence):.2f}",
                            "Ambiguo": "Sí" if bool(r.is_ambiguous_case) else "No",
                            "Nota revisor": str(r.reviewer_note),
                            "Fuente": str(r.source_url),
                        }
                        for r in art.audit_detail_df.itertuples(index=False)
                    ]
                )
                st.dataframe(
                    aud_table,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Fuente": st.column_config.LinkColumn(
                            "Fuente oficial", display_text="Abrir ↗"
                        )
                    },
                )

    st.divider()
    st.subheader("4. Explorador de fichas estructuradas y registro prospectivo congelado")

    if not art.extractions_df.empty:
        ef1, ef2 = st.columns(2)
        with ef1:
            topics_avail = sorted(art.extractions_df["topic"].unique().tolist())
            sel_topics = st.multiselect(
                "Filtrar por tema",
                options=topics_avail,
                default=topics_avail,
                format_func=lambda t: TOPIC_LABELS.get(t, t),
            )
        with ef2:
            dirs_avail = sorted(art.extractions_df["direction_hypothesis"].unique().tolist())
            sel_dirs = st.multiselect(
                "Filtrar por hipótesis direccional (no es medición causal)",
                options=dirs_avail,
                default=dirs_avail,
                format_func=lambda d: DIRECTION_LABELS.get(d, d),
            )

        ext_filt = art.extractions_df.loc[
            art.extractions_df["topic"].isin(sel_topics)
            & art.extractions_df["direction_hypothesis"].isin(sel_dirs)
        ]

        ext_table = pd.DataFrame(
            [
                {
                    "Publicado": str(r.published_at)[:10],
                    "Disponible": str(r.available_at)[:16],
                    "Tema": TOPIC_LABELS.get(str(r.topic), str(r.topic)),
                    "Hipótesis dirección": DIRECTION_LABELS.get(
                        str(r.direction_hypothesis), str(r.direction_hypothesis)
                    ),
                    "Horizonte": HORIZON_LABELS.get(str(r.horizon), str(r.horizon)),
                    "Entidades": str(r.entities),
                    "Conf. verbal": f"{float(r.confidence):.2f}",
                    "Revisión": REVIEW_STATUS_LABELS.get(
                        str(r.review_status), str(r.review_status)
                    ),
                    "Evidencia": str(r.evidence_span)[:120],
                    "Enlace": str(r.source_url),
                }
                for r in ext_filt.head(60).itertuples(index=False)
            ]
        )
        st.dataframe(
            ext_table,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Enlace": st.column_config.LinkColumn("Fuente oficial", display_text="Abrir ↗")
            },
        )

    st.markdown(
        "**Primera prueba prospectiva (registro congelado con SHA-256 antes del resultado)**"
    )
    p1, p2, p3 = st.columns(3)
    p1.metric("Entradas congeladas totales", int(prosp_meta.get("total_frozen_entries", 0)))
    p2.metric("Congeladas en esta corrida", int(prosp_meta.get("newly_frozen_count", 0)))
    matured_prosp = (
        int((art.prospective_eval_df["status"] == "madurado_prospectivo").sum())
        if not art.prospective_eval_df.empty
        else 0
    )
    p3.metric("Entradas prospectivas maduradas", matured_prosp)
    ledger_label = prosp_meta.get(
        "ledger_path",
        "artifacts/prospective_ledger/frozen_extractions.jsonl",
    )
    st.caption(
        f"Archivo append-only: `{ledger_label}`. "
        "Las entradas congeladas hoy se evalúan únicamente cuando madura el dólar futuro "
        "posterior a la fecha de congelamiento."
    )

    st.divider()
    st.subheader("5. Descargas reproducibles y metodología")
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="Descargar comparación Ablation (CSV)",
            data=art.ablation_comparison_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{man.get('ablation_id', 'ablation_v1')}_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label=f"Descargar fichas estructuradas ({len(art.extractions_df)} filas, CSV)",
            data=art.extractions_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{man.get('ablation_id', 'ablation_v1')}_extractions.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="Descargar auditoría humana (CSV)",
            data=art.audit_detail_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{man.get('ablation_id', 'ablation_v1')}_audit.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with st.expander("Ficha metodológica — Etapa 5 (LLM como extractor y experimento)"):
        st.markdown(
            """
            - **Esquema de extracción:** validado con `Pydantic` (`event_id`, `source_url`,
              `published_at`, `available_at`, `topic`, `entities`, `direction_hypothesis`,
              `horizon`, `evidence_span`, `confidence`, `model_version`, `prompt_version`,
              `review_status`). La dirección es una hipótesis ex ante del extractor, no un efecto.
            - **Backends intercambiables y licencias:** soporta alternativa manual/baseline local
              (costo 0 USD, sin terceros), LLM local compatible con OpenAI (ej. Ollama) y Gemini
              API sujetos a `allowed_third_party_sources`, tope de lote y presupuesto máximo.
            - **Protocolo Ablation:** mismos cortes y embargo de Etapa 3
              (`development <= 2024-12-31`, `holdout 2025+`), incertidumbre por *moving block
              bootstrap* (`bloque >= h`) y cero tuning en holdout.
            - **Conocimiento posterior:** toda evaluación retrospectiva con LLM lleva advertencia;
              la validación estricta se construye con el registro prospectivo congelado. Ver
              `docs/metodologia_llm.md`.
            """
        )


if __name__ == "__main__":
    main()
