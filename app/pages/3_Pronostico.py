"""Página «Pronóstico» — Etapa 3: Modelos probabilísticos, umbrales y alertas."""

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
    build_calibration_curve_chart,
    build_feature_importance_chart,
    build_latest_fan_chart,
    build_subperiod_coverage_chart,
    build_subperiod_mae_chart,
    build_threshold_distribution_chart,
    build_tournament_backtest_chart,
)
from components.credentials import resolve_bcch_credentials  # noqa: E402
from components.status import render_forecast_freshness_banner  # noqa: E402
from radar_dolar.config import DEFAULT_SETTINGS  # noqa: E402
from radar_dolar.evaluation import PRIMARY_BENCHMARK_ID, load_forecast_config  # noqa: E402
from radar_dolar.features import feature_catalog_to_dataframe  # noqa: E402
from radar_dolar.forecasts import StudentTDistribution  # noqa: E402
from radar_dolar.ingestion import BCChCredentials  # noqa: E402
from radar_dolar.ops import evaluate_forecast_freshness, load_ops_config  # noqa: E402
from radar_dolar.pipelines import (  # noqa: E402
    ForecastLoadOutcome,
    get_forecasts_with_fallback,
)
from radar_dolar.scenarios import format_clp  # noqa: E402

SPLIT_LABELS: dict[str, str] = {
    "development": "Desarrollo (≤ 2024)",
    "holdout": "Periodo final / Holdout (2025+, sin tuning)",
}

STATUS_LABELS: dict[str, str] = {
    "active": "Activa (Etapa 3)",
    "active_stage6": "Verificada y activa (Etapa 6 — Laboratorio de escenarios)",
    "planned_pending_verification": "Pendiente de verificación (fuente/licencia/corte)",
    "excluded_no_vintages": "Excluida (revisable sin vintages históricos)",
}


@st.cache_data(ttl=3600, show_spinner="Cargando modelos probabilísticos y alertas (Etapa 3)...")
def _load_forecast_outcome(
    token: str | None,
    user: str | None,
    password: str | None,
    force_recompute: bool = False,
) -> ForecastLoadOutcome:
    creds = BCChCredentials(token=token, user=user, password=password)
    cfg = load_forecast_config()
    return get_forecasts_with_fallback(
        credentials=creds,
        config=cfg,
        timezone=DEFAULT_SETTINGS.timezone,
        cutoff_hour=DEFAULT_SETTINGS.cutoff_hour,
        force_recompute=force_recompute,
        allow_live_retrain=force_recompute,
    )


def _format_quantile_metrics(df: pd.DataFrame, comparison_df: pd.DataFrame) -> pd.DataFrame:
    gain_map = {}
    if not comparison_df.empty:
        for row in comparison_df.itertuples(index=False):
            gain_map[str(row.model_id)] = float(row.pinball_gain_vs_bench_pct)

    rows = [
        {
            "Modelo": row.model_name,
            "N obs.": int(row.n_obs),
            "MAE (CLP)": format_clp(row.mae_clp, decimals=2),
            "Mediana |err| (CLP)": format_clp(row.median_ae_clp, decimals=2),
            "Pinball q10": f"{row.pinball_q10:.5f}",
            "Pinball q50": f"{row.pinball_q50:.5f}",
            "Pinball q90": f"{row.pinball_q90:.5f}",
            "Pinball prom.": f"{row.mean_pinball_loss:.5f}",
            "Δ Pinball vs. RW": f"{gain_map.get(str(row.model_id), 0.0):+.2f}%",
            "Cobertura 80%": f"{row.coverage_80_pct:.1f}%",
            "Ancho prom. (CLP)": format_clp(row.avg_width_clp, decimals=2),
            "Ancho prom. (%)": f"{row.avg_width_pct:.2f}%",
        }
        for row in df.sort_values("mean_pinball_loss").itertuples(index=False)
    ]
    return pd.DataFrame(rows)


def _format_shock_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "Modelo": row.model_name,
            "N obs.": int(row.n_obs),
            "Brier": f"{row.brier_score:.4f}",
            "BSS vs. benchmark": (
                f"{row.brier_skill_score * 100:+.2f}%" if pd.notna(row.brier_skill_score) else "n/d"
            ),
            "Log-Loss": f"{row.log_loss:.4f}",
            "ROC-AUC": f"{row.roc_auc:.3f}" if pd.notna(row.roc_auc) else "n/d",
            "PR-AUC": f"{row.pr_auc:.3f}" if pd.notna(row.pr_auc) else "n/d",
            "ECE": f"{row.ece:.4f}" if pd.notna(row.ece) else "n/d",
            "Umbral (dev)": f"{row.decision_threshold * 100:.1f}%",
            "Precisión": f"{row.precision * 100:.1f}%",
            "Recobrado": f"{row.recall * 100:.1f}%",
            "F1": f"{row.f1:.3f}",
            "Tasa alerta": f"{row.alert_rate_pct:.1f}%",
        }
        for row in df.sort_values("brier_score").itertuples(index=False)
    ]
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(
        page_title="Pronóstico — Radar de shocks USD/CLP",
        page_icon="📈",
        layout="wide",
    )

    st.title("Pronóstico probabilístico y alertas USD/CLP")
    st.markdown(
        "Distribución estimada a **1, 5 y 20 observaciones hábiles**, probabilidad de superar un "
        "umbral elegido y alerta de movimientos fuertes (`|retorno a 5 obs.| > 2,0%`), evaluados "
        "contra benchmarks simples bajo estricta separación temporal y embargo. "
        "*Uso educativo y de investigación; no constituye recomendación financiera.*"
    )

    creds = resolve_bcch_credentials()
    h_col, btn_col = st.columns([5, 1])
    recompute = False
    with btn_col:
        if st.button("Recalcular modelos", use_container_width=True):
            _load_forecast_outcome.clear()
            recompute = True
    with h_col:
        st.subheader("1. Emisión vigente, trazabilidad y veredicto frente a benchmarks")

    outcome = _load_forecast_outcome(creds.token, creds.user, creds.password, recompute)
    if outcome.artifacts is None:
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.info(f"**Pronósticos no disponibles** — {outcome.message}{detail}")
        return

    art = outcome.artifacts
    manifest = art.manifest
    cfg_meta = manifest.get("config", {})

    if outcome.mode in ("live", "precomputed"):
        badge = (
            "Artefactos precalculados vigentes"
            if outcome.mode == "precomputed"
            else "Modelos recalculados (BCCh en vivo)"
        )
        st.success(f"**{badge}** — {outcome.message}")
    else:
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.warning(f"**Respaldo local (desactualizado)** — {outcome.message}{detail}")

    latest_date_str = str(manifest.get("latest_cutoff_date", "n/d"))
    latest_ref_price = float(manifest.get("latest_reference_price_clp") or 0.0)
    embargo_meta = manifest.get("embargo_counts", {})

    ops_cfg = load_ops_config()
    freshness = evaluate_forecast_freshness(
        latest_date_str,
        config=ops_cfg,
        load_mode=outcome.mode,
    )
    render_forecast_freshness_banner(freshness)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fecha de emisión (corte t)", latest_date_str)
    m2.metric(
        "Dólar observado de referencia",
        format_clp(latest_ref_price, decimals=2) if latest_ref_price > 0 else "n/d",
    )
    m3.metric("Versión de datos", str(manifest.get("data_version", "n/d")))
    m4.metric(
        "Pronósticos maduros evaluados",
        f"{int(manifest.get('matured_predictions', 0)):,}".replace(",", "."),
    )

    st.caption(
        f"Corte horario: `18:00 {manifest.get('timezone', DEFAULT_SETTINGS.timezone)}` · "
        f"Generado Santiago: `{str(manifest.get('generated_at_santiago', 'n/d'))[:19]}` · "
        f"Embargo excluido (obs.): `{', '.join(f'h={k}: {v}' for k, v in embargo_meta.items())}`"
    )

    # Veredicto honesto: si LightGBM no mejora al benchmark, reportarlo explícitamente
    dev_comp = (
        art.benchmark_comparison_df.loc[art.benchmark_comparison_df["split"] == "development"]
        if not art.benchmark_comparison_df.empty
        else pd.DataFrame()
    )
    holdout_comp = (
        art.benchmark_comparison_df.loc[art.benchmark_comparison_df["split"] == "holdout"]
        if not art.benchmark_comparison_df.empty
        else pd.DataFrame()
    )
    if not dev_comp.empty:
        lgbm_dev = dev_comp.loc[dev_comp["model_id"] == "lgbm_quantile"]
        lgbm_wins = int(lgbm_dev["beats_benchmark_pinball"].sum()) if not lgbm_dev.empty else 0
        total_h = int(dev_comp["horizon_obs"].nunique())
        garch_dev = dev_comp.loc[dev_comp["model_id"] == "garch_t_volatility"]
        garch_wins = int(garch_dev["beats_benchmark_pinball"].sum()) if not garch_dev.empty else 0

        if lgbm_wins < total_h:
            st.info(
                f"**Transparencia metodológica (benchmark vs. ML):** en el periodo de desarrollo "
                f"(`<= {cfg_meta.get('development_end_date', '2024-12-31')}`), **LightGBM "
                f"cuantílico** solo superó al benchmark `Nivel sin cambio (RW)` en **{lgbm_wins} "
                f"de {total_h}** horizontes (por pérdida pinball), mientras que **GARCH(1,1)-t** "
                f"lo superó en **{garch_wins} de {total_h}**. Conforme al principio del proyecto, "
                "se reportan todos los resultados y la referencia benchmark/estadística se "
                "conserva como línea base activa."
            )

    st.divider()
    st.subheader("2. Pronóstico probabilístico vigente por horizonte (1, 5 y 20 obs.)")

    if not freshness.operational_forecasts_enabled:
        st.warning(
            "**Bloque operativo desactivado por política de frescura:** "
            f"la última fecha válida registrada es `{latest_date_str}` "
            f"({freshness.age_business_days if freshness.age_business_days is not None else 'n/d'} "
            f"días hábiles de antigüedad; límite permitido: {freshness.max_age_business_days} "
            "días hábiles). Para no presentar pronósticos vencidos como actuales, las emisiones "
            "operativas permanecen bloqueadas hasta completar una actualización válida. "
            "Puedes consultar el desempeño histórico y calibración en las secciones inferiores "
            "o revisar el estado del sistema en la página **Estado y Comunidad**."
        )
    elif not art.latest_forecasts_df.empty and latest_ref_price > 0:
        latest_models = sorted(art.latest_forecasts_df["model_name"].unique().tolist())
        default_idx = 0
        for idx, name in enumerate(latest_models):
            if "GARCH" in name:
                default_idx = idx
                break
        selected_latest_model = st.selectbox(
            "Modelo a visualizar en el abanico multi-horizonte",
            options=latest_models,
            index=default_idx,
        )
        model_latest = art.latest_forecasts_df.loc[
            art.latest_forecasts_df["model_name"] == selected_latest_model
        ]
        bench_latest = art.latest_forecasts_df.loc[
            art.latest_forecasts_df["model_id"] == PRIMARY_BENCHMARK_ID
        ]
        overlay_bench = (
            bench_latest if str(model_latest["model_id"].iloc[0]) != PRIMARY_BENCHMARK_ID else None
        )

        st.plotly_chart(
            build_latest_fan_chart(
                model_latest,
                model_name=selected_latest_model,
                cutoff_date_str=latest_date_str,
                reference_price_clp=latest_ref_price,
                benchmark_latest_df=overlay_bench,
            ),
            use_container_width=True,
        )

        table_rows = [
            {
                "Horizonte": f"{int(r.horizon_obs)} obs. hábil"
                if int(r.horizon_obs) == 1
                else f"{int(r.horizon_obs)} obs. hábiles",
                "q10 (CLP)": format_clp(r.pred_price_q10, decimals=2),
                "Mediana q50 (CLP)": format_clp(r.pred_price_q50, decimals=2),
                "q90 (CLP)": format_clp(r.pred_price_q90, decimals=2),
                "Banda 80% retorno": (
                    f"[{r.pred_return_q10 * 100:+.2f}%, {r.pred_return_q90 * 100:+.2f}%]"
                ),
                "Ancho banda (CLP)": format_clp(r.pred_price_q90 - r.pred_price_q10, decimals=2),
                "Versión modelo": r.model_version,
            }
            for r in model_latest.sort_values("horizon_obs").itertuples(index=False)
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("3. Probabilidad estimada de superar un umbral elegido")
    st.markdown(
        "Tres cuantiles aislados (`0,10 / 0,50 / 0,90`) **no** definen una distribución completa "
        "ni permiten interpolar probabilidades de cualquier umbral. Esta calculadora utiliza la "
        "**distribución predictiva explícita Student-t (`GARCH(1,1)-t`)** y muestra junto al "
        "resultado su verificación de calibración fuera de muestra."
    )

    garch_latest = art.latest_forecasts_df.loc[
        (art.latest_forecasts_df["model_id"] == "garch_t_volatility")
        & (art.latest_forecasts_df["dist_family"] == "student_t")
    ]
    if not freshness.operational_forecasts_enabled:
        st.info(
            "**Calculadora operativa desactivada:** requiere una emisión reciente dentro del "
            f"umbral de {freshness.max_age_business_days} días hábiles. "
            f"Última fecha válida: `{latest_date_str}`."
        )
    elif not garch_latest.empty and latest_ref_price > 0:
        horizons_dist = sorted(int(h) for h in garch_latest["horizon_obs"].unique().tolist())
        u1, u2 = st.columns(2)
        with u1:
            th_horizon = st.selectbox(
                "Horizonte para el umbral",
                options=horizons_dist,
                index=min(1, len(horizons_dist) - 1),
                format_func=lambda h: f"h = {h} obs. hábil" if h == 1 else f"h = {h} obs. hábiles",
                key="threshold_horizon",
            )
        with u2:
            default_threshold = round(latest_ref_price * 1.02, 0)
            threshold_clp = st.number_input(
                "Umbral objetivo de tipo de cambio (CLP/USD)",
                min_value=max(100.0, round(latest_ref_price * 0.5, 0)),
                max_value=round(latest_ref_price * 2.0, 0),
                value=float(default_threshold),
                step=5.0,
                format="%.2f",
            )

        g_row = garch_latest.loc[garch_latest["horizon_obs"] == th_horizon].iloc[0]
        dist = StudentTDistribution(
            df=float(g_row["dist_df"]),
            loc=float(g_row["dist_loc"]),
            scale=float(g_row["dist_scale"]),
            horizon_obs=th_horizon,
        )
        prob_above = dist.prob_exceed_price(threshold_clp, latest_ref_price)
        prob_below = 1.0 - prob_above

        # Calibración observada de esta distribución en desarrollo y holdout
        cal_rows = (
            art.distribution_calibration_df.loc[
                art.distribution_calibration_df["horizon_obs"] == th_horizon
            ]
            if not art.distribution_calibration_df.empty
            else pd.DataFrame()
        )
        cal_ok_all = bool(cal_rows["is_calibrated_ok"].all()) if not cal_rows.empty else False

        p1, p2, p3 = st.columns(3)
        p1.metric(
            f"P(USD/CLP > {format_clp(threshold_clp, decimals=2)})",
            f"{prob_above * 100:.1f}%",
        )
        p2.metric(
            f"P(USD/CLP ≤ {format_clp(threshold_clp, decimals=2)})",
            f"{prob_below * 100:.1f}%",
        )
        p3.metric(
            "Estado de calibración (distribución explícita)",
            "Calibrada (dentro de ±10 pp)" if cal_ok_all else "Revisar subperiodos",
        )

        if not cal_ok_all:
            st.warning(
                "La cobertura o uniformidad PIT de esta distribución presenta desvíos en algún "
                "subperiodo; interpreta esta probabilidad con cautela."
            )

        st.plotly_chart(
            build_threshold_distribution_chart(
                dist_df_val=dist.df,
                dist_loc=dist.loc,
                dist_scale=dist.scale,
                reference_price_clp=latest_ref_price,
                threshold_price_clp=threshold_clp,
                horizon_obs=th_horizon,
                prob_exceed=prob_above,
            ),
            use_container_width=True,
        )

        if not cal_rows.empty:
            cal_display = pd.DataFrame(
                [
                    {
                        "Partición": SPLIT_LABELS.get(str(r.split), str(r.split)),
                        "N obs.": int(r.n_obs),
                        "PIT promedio (ideal 0,50)": f"{r.pit_mean:.3f}",
                        "PIT desv. (ideal 0,289)": f"{r.pit_std:.3f}",
                        "Cobertura 50%": f"{r.coverage_50_pct:.1f}%",
                        "Cobertura 80%": f"{r.coverage_80_pct:.1f}%",
                        "Brier P(r > 0)": f"{r.brier_up:.4f}",
                        "Brier P(|r| > 2%)": f"{r.brier_abs_threshold:.4f}",
                    }
                    for r in cal_rows.itertuples(index=False)
                ]
            )
            st.dataframe(cal_display, use_container_width=True, hide_index=True)

    st.divider()
    shock_th_pct = float(cfg_meta.get("shock_threshold_return", 0.02)) * 100.0
    shock_h = int(cfg_meta.get("shock_horizon_obs", 5))
    st.subheader(
        f"4. Alerta de movimiento fuerte (|retorno a {shock_h} obs.| > {shock_th_pct:.1f}%)"
    )

    if not art.shock_predictions_df.empty:
        if not freshness.operational_forecasts_enabled:
            st.info(
                "**Alertas operativas vigentes desactivadas por frescura:** "
                f"último corte válido `{latest_date_str}`. Se mantiene visible la calibración "
                "histórica fuera de muestra del clasificador de shocks."
            )
        else:
            latest_shock_idx = int(art.shock_predictions_df["cutoff_index"].max())
            latest_shocks = art.shock_predictions_df.loc[
                art.shock_predictions_df["cutoff_index"] == latest_shock_idx
            ].sort_values("model_id")
            dev_thresholds = manifest.get("shock_decision_thresholds_dev", {})

            cols_alert = st.columns(max(1, len(latest_shocks)))
            for col, row in zip(cols_alert, latest_shocks.itertuples(index=False), strict=False):
                th_val = float(dev_thresholds.get(str(row.model_id), 0.25))
                active_alert = float(row.pred_shock_prob) >= th_val
                col.metric(
                    str(row.model_name),
                    f"{row.pred_shock_prob * 100:.1f}%",
                    delta=(
                        f"Sobre umbral dev ({th_val * 100:.1f}%)"
                        if active_alert
                        else f"Bajo umbral dev ({th_val * 100:.1f}%)"
                    ),
                    delta_color="inverse" if active_alert else "off",
                )

        shock_splits = [
            s
            for s in ("development", "holdout")
            if not art.shock_metrics_df.empty and s in set(art.shock_metrics_df["split"].unique())
        ]
        if shock_splits:
            selected_shock_split = st.selectbox(
                "Partición para evaluar el clasificador de shocks",
                options=shock_splits,
                format_func=lambda k: SPLIT_LABELS.get(k, k),
                key="shock_split_selector",
            )
            sm_sub = art.shock_metrics_df.loc[art.shock_metrics_df["split"] == selected_shock_split]
            st.dataframe(
                _format_shock_metrics(sm_sub),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "El **umbral de decisión** se fija exclusivamente en el periodo de desarrollo y "
                "permanece congelado al evaluar holdout. **BSS > 0%** indica mejora en Brier "
                "frente a la tasa histórica móvil."
            )

            sc_sub = art.shock_calibration_df.loc[
                art.shock_calibration_df["split"] == selected_shock_split
            ]
            if not sc_sub.empty:
                st.plotly_chart(
                    build_calibration_curve_chart(
                        sc_sub,
                        split_label=SPLIT_LABELS.get(selected_shock_split, selected_shock_split),
                        shock_threshold_pct=shock_th_pct,
                    ),
                    use_container_width=True,
                )

    st.divider()
    st.subheader("5. Comparación de desempeño cuantílico vs. benchmarks y subperiodos")

    available_splits = [
        split
        for split in ("development", "holdout")
        if split in set(art.metrics_overall_df["split"].unique())
    ]
    available_horizons = sorted(
        int(h) for h in art.metrics_overall_df["horizon_obs"].unique().tolist()
    )

    f1, f2 = st.columns(2)
    with f1:
        selected_split = st.selectbox(
            "Partición temporal",
            options=available_splits,
            format_func=lambda key: SPLIT_LABELS.get(key, key),
            key="forecast_eval_split",
        )
    with f2:
        selected_horizon = st.selectbox(
            "Horizonte (observaciones hábiles)",
            options=available_horizons,
            format_func=lambda h: f"h = {h} observación" if h == 1 else f"h = {h} observaciones",
            key="forecast_eval_horizon",
        )

    if selected_split == "holdout":
        st.info(
            "**Periodo final cronológico (Holdout):** reservado exclusivamente para evaluación "
            "fuera de muestra; ningún hiperparámetro ni umbral de alerta se ajustó aquí."
        )

    filtered_metrics = art.metrics_overall_df.loc[
        (art.metrics_overall_df["split"] == selected_split)
        & (art.metrics_overall_df["horizon_obs"] == selected_horizon)
    ]
    filtered_comp = (
        (holdout_comp if selected_split == "holdout" else dev_comp)
        if not art.benchmark_comparison_df.empty
        else pd.DataFrame()
    )
    if not filtered_comp.empty:
        filtered_comp = filtered_comp.loc[filtered_comp["horizon_obs"] == selected_horizon]

    if not filtered_metrics.empty:
        st.dataframe(
            _format_quantile_metrics(filtered_metrics, filtered_comp),
            use_container_width=True,
            hide_index=True,
        )

    # Diagnóstico de cuantiles cruzados
    crossing_meta = manifest.get("crossing_summary", {})
    by_model_cross = crossing_meta.get("by_model", {})
    if by_model_cross:
        cross_parts = [
            f"`{mid}`: {info.get('crossings_detected', 0)}/{info.get('total_forecasts', 0)} "
            f"({info.get('crossing_rate_pct', 0.0):.2f}%)"
            for mid, info in by_model_cross.items()
        ]
        st.caption(
            f"**Control de cuantiles cruzados:** {' · '.join(cross_parts)}. "
            f"Método: {crossing_meta.get('correction_method', 'Reordenamiento monótono')}."
        )

    matured_subset = art.predictions_df.loc[
        art.predictions_df["is_matured"]
        & (art.predictions_df["split"] == selected_split)
        & (art.predictions_df["horizon_obs"] == selected_horizon)
    ]
    if not matured_subset.empty:
        model_opts = sorted(matured_subset["model_name"].unique().tolist())
        sel_curve_model = st.selectbox(
            "Modelo a inspeccionar en serie retrospectiva",
            options=model_opts,
            key="forecast_curve_model",
        )
        curve_df = matured_subset.loc[matured_subset["model_name"] == sel_curve_model]
        st.plotly_chart(
            build_tournament_backtest_chart(
                curve_df,
                model_name=sel_curve_model,
                horizon_obs=selected_horizon,
                split_label=SPLIT_LABELS.get(selected_split, selected_split),
            ),
            use_container_width=True,
        )

    sub_year = art.metrics_by_year_df.loc[
        (art.metrics_by_year_df["split"] == selected_split)
        & (art.metrics_by_year_df["horizon_obs"] == selected_horizon)
    ]
    if not sub_year.empty:
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(
                build_subperiod_mae_chart(sub_year, horizon_obs=selected_horizon),
                use_container_width=True,
            )
        with g2:
            st.plotly_chart(
                build_subperiod_coverage_chart(sub_year, horizon_obs=selected_horizon),
                use_container_width=True,
            )

    st.divider()
    st.subheader("6. Importancia descriptiva (no causal) y catálogo de variables")

    if not art.feature_importance_df.empty:
        imp_sub = art.feature_importance_df.loc[
            art.feature_importance_df["horizon_obs"] == selected_horizon
        ]
        if not imp_sub.empty:
            st.plotly_chart(
                build_feature_importance_chart(imp_sub, horizon_obs=selected_horizon),
                use_container_width=True,
            )
            st.caption(
                "**Advertencia metodológica:** la importancia de variables en árboles de decisión "
                "refleja exclusivamente contribución descriptiva dentro del ajuste; **no** debe "
                "interpretarse como efecto causal sobre el tipo de cambio."
            )

    with st.expander("Catálogo de variables, disponibilidad y límite de vintages", expanded=False):
        cat_df = feature_catalog_to_dataframe()
        cat_display = pd.DataFrame(
            [
                {
                    "Variable": r.name,
                    "Grupo": r.group,
                    "Estado": STATUS_LABELS.get(str(r.status), str(r.status)),
                    "Fuente": r.source,
                    "Frecuencia": r.frequency,
                    "Rezago": r.publication_lag,
                    "Revisable": "Sí" if r.revisable else "No",
                    "Regla de disponibilidad": r.availability_rule,
                }
                for r in cat_df.itertuples(index=False)
            ]
        )
        st.dataframe(cat_display, use_container_width=True, hide_index=True)
        st.markdown(
            "**Política de vintages:** las series macroeconómicas mensuales revisables (IMACEC, "
            "IPC) quedan excluidas de conclusiones estrictas mientras no se disponga de "
            "versiones históricas (*vintages*) fechadas. Las series exógenas de mercado (cobre, "
            "dólar global, monedas pares y tasas) se incorporarán solo tras verificar licencia, "
            "calendario y hora efectiva de publicación."
        )

    st.divider()
    st.subheader("7. Descarga reproducible y ficha metodológica")
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="Descargar emisión vigente (CSV)",
            data=art.latest_forecasts_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{manifest.get('forecast_id', 'forecast_v1')}_latest.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="Descargar métricas cuantílicas (CSV)",
            data=art.metrics_overall_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{manifest.get('forecast_id', 'forecast_v1')}_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="Descargar métricas de alertas (CSV)",
            data=art.shock_metrics_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{manifest.get('forecast_id', 'forecast_v1')}_shock_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with st.expander("Ficha metodológica — Etapa 3 (Modelos probabilísticos y alertas)"):
        st.markdown(
            """
            - **Protocolo temporal:** reentrenamiento walk-forward periódico sobre observaciones ya
              maduras (`s + h <= t`), misma partición cronológica (`development <= 2024-12-31`,
              `holdout 2025+`) y embargo de `h` observaciones que en el Torneo v1.
            - **Modelos comparados:**
              1. `Nivel sin cambio (RW + bandas empíricas)` y `Mediana móvil empírica` (benchmarks).
              2. `GARCH(1,1)-t`: volatilidad condicional con proyección multi-horizonte y
                 distribución predictiva explícita Student-t para probabilidades de umbral.
              3. `LightGBM cuantílico (0,10 / 0,50 / 0,90)`: regresión regularizada sobre 25
                 variables causales endógenas, con detección y reordenamiento monótono ante cruces.
            - **Alertas de shock:** clasificadores separados (`LightGBM` con calibración Platt
              temporal con embargo interno, `Regresión logística`, probabilidad analítica
              `GARCH-t` y `Tasa histórica móvil` como benchmark), evaluados en Brier, BSS, curva
              de calibración y Precisión/Recobrado con umbral fijado exclusivamente en desarrollo.
            - **Límites:** estos pronósticos son experimentales y educativos; no constituyen señales
              de trading ni asesoría financiera. Ver `docs/metodologia_pronostico.md`.
            """
        )


if __name__ == "__main__":
    main()
