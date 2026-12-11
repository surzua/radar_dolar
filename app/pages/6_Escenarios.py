"""Página «Laboratorio de escenarios» — Etapa 6: Exploración condicional USD/CLP."""

from __future__ import annotations

import contextlib
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = APP_DIR.parent / "src"
for _path in (SRC_DIR, APP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from components.charts import (  # noqa: E402
    build_conditional_sensitivity_chart,
    build_conditional_surface_heatmap,
    build_conditional_vs_unconditional_chart,
    build_scenario_support_2d_chart,
)
from components.credentials import resolve_bcch_credentials  # noqa: E402
from radar_dolar.config import DEFAULT_SETTINGS  # noqa: E402
from radar_dolar.evaluation import load_scenarios_config  # noqa: E402
from radar_dolar.ingestion import BCChCredentials  # noqa: E402
from radar_dolar.news import events_to_dataframe, load_curated_events  # noqa: E402
from radar_dolar.pipelines import (  # noqa: E402
    ScenariosLoadOutcome,
    get_scenarios_with_fallback,
)
from radar_dolar.scenarios import (  # noqa: E402
    NON_CAUSAL_SCENARIO_DISCLAIMER,
    SUPPORT_STATUS_LABELS,
    build_scenario_card,
    format_clp,
    format_signed_clp,
    format_usd,
    parse_scenario_query_params,
    predict_single_conditional_scenario,
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "conditional_linear_qr": "Regresión cuantílica lineal condicional (L1)",
    "conditional_lgbm_qr": "LightGBM cuantílico condicional",
}

REGIME_LABELS: dict[str, str] = {
    "ex_ante_operational": "Pronóstico operativo ex ante (solo datos ≤ t)",
    "conditional_retrospective_oracle": "Condicional retrospectivo (escenario ex post [t, t+h])",
}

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


@st.cache_data(ttl=3600, show_spinner="Cargando Laboratorio de escenarios (Etapa 6)...")
def _load_scenarios_outcome(
    token: str | None,
    user: str | None,
    password: str | None,
    force_recompute: bool = False,
) -> ScenariosLoadOutcome:
    creds = BCChCredentials(token=token, user=user, password=password)
    cfg = load_scenarios_config()
    return get_scenarios_with_fallback(
        credentials=creds,
        config=cfg,
        timezone=DEFAULT_SETTINGS.timezone,
        cutoff_hour=DEFAULT_SETTINGS.cutoff_hour,
        force_recompute=force_recompute,
        allow_live_retrain=force_recompute,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _load_curated_events_index() -> pd.DataFrame:
    curated_path = APP_DIR.parent / "data" / "events" / "curated_events.jsonl"
    if not curated_path.exists():
        return pd.DataFrame()
    try:
        records, _ = load_curated_events(curated_path)
        df = events_to_dataframe(records)
        if not df.empty and "available_cutoff_date" in df.columns:
            df["available_cutoff_date"] = pd.to_datetime(df["available_cutoff_date"]).dt.date
        return df
    except (OSError, ValueError):
        return pd.DataFrame()


def _find_matching_events_label(
    cutoff_date: Any,
    target_date: Any,
    events_df: pd.DataFrame,
) -> str:
    if events_df.empty or "available_cutoff_date" not in events_df.columns:
        return "—"
    mask = (events_df["available_cutoff_date"] >= cutoff_date) & (
        events_df["available_cutoff_date"] <= target_date
    )
    matched = events_df.loc[mask]
    if matched.empty:
        return "—"
    titles = matched["title"].astype(str).tolist()
    if len(titles) == 1:
        return titles[0][:65] + ("…" if len(titles[0]) > 65 else "")
    return f"{titles[0][:52]}… (+{len(titles) - 1} más)"


def _build_copper_sensitivity_curve(
    model: Any,
    support_eval: Any,
    *,
    latest_state: dict[str, float],
    reference_price_clp: float,
    fixed_global_usd_pct: float,
    cu_min: float,
    cu_max: float,
    n_points: int = 41,
) -> pd.DataFrame:
    cu_vals = np.linspace(cu_min, cu_max, n_points)
    rows: list[dict[str, Any]] = []
    for cu_val in cu_vals:
        sup = support_eval.evaluate(float(cu_val), float(fixed_global_usd_pct))
        if sup.is_blocked:
            rows.append(
                {
                    "copper_pct": float(cu_val),
                    "is_blocked": True,
                    "n_comparable_obs": sup.n_comparable_obs,
                    "pred_price_q10": float("nan"),
                    "pred_price_q50": float("nan"),
                    "pred_price_q90": float("nan"),
                }
            )
        else:
            fc = predict_single_conditional_scenario(
                model,
                latest_state=latest_state,
                reference_price_clp=reference_price_clp,
                copper_pct=float(cu_val),
                global_usd_pct=float(fixed_global_usd_pct),
            )
            rows.append(
                {
                    "copper_pct": float(cu_val),
                    "is_blocked": False,
                    "n_comparable_obs": sup.n_comparable_obs,
                    "pred_price_q10": fc.pred_price_q10,
                    "pred_price_q50": fc.pred_price_q50,
                    "pred_price_q90": fc.pred_price_q90,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(
        page_title="Laboratorio de escenarios — Radar de shocks USD/CLP",
        page_icon="🎛️",
        layout="wide",
    )

    st.title("Laboratorio de escenarios condicionales USD/CLP")
    st.markdown(
        "Explora la **distribución condicional estimada** del USD/CLP a horizonte definido "
        "bajo variaciones hipotéticas de **cobre BML** (`F019.PPB.PRE.100.D`) y **Dólar Global "
        "G6 sin CLP** (`USDG_BCCH_G6`, paridades oficiales BCCh), con control estricto de "
        "soporte histórico conjunto en 2D."
    )
    st.info(
        "**Distinción clave (supuesto ≠ pronóstico ≠ causalidad):** los controles fijan "
        "**valores futuros hipotéticos** durante el horizonte `[t, t+h]`. Este laboratorio "
        "estima una distribución condicional descriptiva a partir de episodios históricos "
        "comparables; **no** es un pronóstico operativo ex ante ni mide el efecto causal de "
        "una intervención."
    )

    creds = resolve_bcch_credentials()
    h_col, btn_col = st.columns([5, 1])
    recompute = False
    with btn_col:
        if st.button("Recalcular laboratorio", use_container_width=True):
            _load_scenarios_outcome.clear()
            recompute = True
    with h_col:
        st.subheader("1. Estado base del modelo y trazabilidad de fuentes")

    outcome = _load_scenarios_outcome(creds.token, creds.user, creds.password, recompute)
    if outcome.artifacts is None:
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.info(f"**Laboratorio no disponible** — {outcome.message}{detail}")
        return

    art = outcome.artifacts
    man = art.manifest
    state = art.latest_state
    available_horizons = art.available_horizons
    if not available_horizons:
        st.warning("No hay modelos condicionales disponibles en los artefactos cargados.")
        return

    if outcome.mode in ("live", "precomputed"):
        badge = (
            "Artefactos precalculados vigentes"
            if outcome.mode == "precomputed"
            else "Laboratorio recalculado con BCCh en vivo"
        )
        st.success(f"**{badge}** — {outcome.message}")
    else:
        detail = f" Detalle técnico: `{outcome.error_detail}`." if outcome.error_detail else ""
        st.warning(f"**Respaldo local (desactualizado)** — {outcome.message}{detail}")

    cutoff_date_str = str(state.get("cutoff_date", man.get("latest_cutoff_date", "n/d")))
    ref_clp = float(state.get("reference_price_clp", 0.0))
    ref_cu = float(state.get("reference_copper_usd_lb", 0.0))
    ref_usdg = float(state.get("reference_global_usd_index", 100.0))
    recommended_map = dict(state.get("recommended_model_by_horizon", {}))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fecha de corte / modelo", cutoff_date_str)
    m2.metric("Dólar observado BCCh", format_clp(ref_clp, decimals=2))
    m3.metric("Cobre refinado BML", f"US$ {ref_cu:.4f} / lb")
    m4.metric("Índice Dólar Global G6", f"{ref_usdg:.2f} (base 100)")

    st.caption(
        f"Versión de datos: `{man.get('data_version', 'n/d')}` · "
        f"Generado Santiago: `{str(man.get('generated_at_santiago', 'n/d'))[:19]}` · "
        f"Series BCCh: `{man.get('sources', {}).get('usd_clp')}`, "
        f"`{man.get('sources', {}).get('copper')}` y paridades `F072` G6 (0% CLP)."
    )

    # Garantizar inicialización de todas las claves de widgets en cada visita
    # (en Streamlit multipágina, al cambiar de pestaña el runtime limpia las claves ligadas a
    # widgets pero conserva claves arbitrarias de session_state).
    default_h = 5 if 5 in available_horizons else available_horizons[0]
    default_model = str(recommended_map.get(str(default_h), "conditional_linear_qr"))
    saved_vals = dict(st.session_state.get("_scen_saved_values", {}))
    qp = parse_scenario_query_params(
        dict(st.query_params),
        allowed_horizons=tuple(available_horizons),
        allowed_models=tuple(MODEL_DISPLAY_NAMES.keys()),
        default_horizon=int(saved_vals.get("scen_horizon", default_h))
        if saved_vals.get("scen_horizon") in available_horizons
        else default_h,
        default_model=str(saved_vals.get("scen_model_id", default_model))
        if saved_vals.get("scen_model_id") in MODEL_DISPLAY_NAMES
        else default_model,
    )
    widget_defaults: dict[str, Any] = {
        "scen_horizon": qp["horizon_obs"],
        "scen_copper_pct": float(saved_vals.get("scen_copper_pct", qp["copper_pct"]))
        if "cu" not in st.query_params
        else qp["copper_pct"],
        "scen_global_usd_pct": float(saved_vals.get("scen_global_usd_pct", qp["global_usd_pct"]))
        if "usdg" not in st.query_params
        else qp["global_usd_pct"],
        "scen_model_id": qp["model_id"],
        "scen_amount_usd": float(saved_vals.get("scen_amount_usd", qp["amount_usd"]))
        if "usd" not in st.query_params
        else qp["amount_usd"],
    }
    for key, default_val in widget_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_val

    if st.session_state["scen_horizon"] not in available_horizons:
        st.session_state["scen_horizon"] = default_h
    if st.session_state["scen_model_id"] not in MODEL_DISPLAY_NAMES:
        st.session_state["scen_model_id"] = default_model

    # Aplicar ajustes pendientes solicitados por botones de preset o "Ajustar al borde"
    if "scen_pending_update" in st.session_state:
        pending = st.session_state.pop("scen_pending_update")
        for key, val in pending.items():
            st.session_state[key] = val

    st.divider()
    st.subheader("2. Configura tu escenario condicional (supuestos futuros en [t, t+h])")

    top_c1, top_c2, top_c3 = st.columns([1.2, 1.8, 1.2])
    with top_c1:
        selected_horizon = int(
            st.selectbox(
                "Horizonte del escenario (obs. hábiles BCCh)",
                options=available_horizons,
                format_func=lambda h: f"h = {h} obs. hábil" if h == 1 else f"h = {h} obs. hábiles",
                key="scen_horizon",
            )
        )

    support_eval = art.get_support_evaluator(selected_horizon)
    bounds = support_eval.slider_bounds_pct
    cu_lo, cu_hi = bounds["copper_pct"]
    usdg_lo, usdg_hi = bounds["global_usd_pct"]

    # Mantener valores dentro de los límites del horizonte seleccionado
    st.session_state["scen_copper_pct"] = float(
        np.clip(float(st.session_state["scen_copper_pct"]), cu_lo, cu_hi)
    )
    st.session_state["scen_global_usd_pct"] = float(
        np.clip(float(st.session_state["scen_global_usd_pct"]), usdg_lo, usdg_hi)
    )

    rec_model_for_h = str(recommended_map.get(str(selected_horizon), "conditional_linear_qr"))
    model_options = list(MODEL_DISPLAY_NAMES.keys())
    with top_c2:
        selected_model_id = str(
            st.selectbox(
                "Modelo condicional",
                options=model_options,
                format_func=lambda mid: (
                    f"{MODEL_DISPLAY_NAMES[mid]} ★ (recomendado dev)"
                    if mid == rec_model_for_h
                    else MODEL_DISPLAY_NAMES[mid]
                ),
                key="scen_model_id",
            )
        )
    with top_c3:
        amount_usd = float(
            st.number_input(
                "Monto en USD a convertir (opcional, Etapa 0)",
                min_value=1.0,
                max_value=1_000_000_000.0,
                step=100.0,
                format="%.2f",
                key="scen_amount_usd",
                help="Traduce la distribución condicional [q10, q50, q90] a pesos chilenos.",
            )
        )

    # Presets macroeconómicos anclados a cuantiles empíricos del horizonte elegido
    presets = support_eval.build_historical_presets()
    st.caption(
        "Escenarios rápidos anclados a cuantiles históricos reales (p10 / p90) de "
        f"`h = {selected_horizon}` obs.:"
    )
    p_cols = st.columns(len(presets))
    for col, preset in zip(p_cols, presets, strict=True):
        with col:
            if st.button(
                preset["label"],
                key=f"preset_{selected_horizon}_{preset['preset_id']}",
                help=preset["description"],
                use_container_width=True,
            ):
                st.session_state["scen_pending_update"] = {
                    "scen_copper_pct": float(preset["copper_pct"]),
                    "scen_global_usd_pct": float(preset["global_usd_pct"]),
                }
                st.rerun()

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        copper_pct = float(
            st.slider(
                f"Variación hipotética del cobre BML en {selected_horizon} obs. (%)",
                min_value=float(cu_lo),
                max_value=float(cu_hi),
                step=0.5,
                format="%+.1f%%",
                key="scen_copper_pct",
            )
        )
        implied_cu = ref_cu * (1.0 + copper_pct / 100.0)
        st.caption(
            f"Nivel supuesto de cobre: **`US$ {implied_cu:.4f}/lb`** · "
            f"Rango histórico p01–p99 (h={selected_horizon}): "
            f"`[{support_eval.evaluate(0.0, 0.0).copper_range_p01_p99_pct[0]:+.1f}%, "
            f"{support_eval.evaluate(0.0, 0.0).copper_range_p01_p99_pct[1]:+.1f}%]`"
        )
    with s_col2:
        global_usd_pct = float(
            st.slider(
                f"Variación hipotética del Dólar Global G6 en {selected_horizon} obs. (%)",
                min_value=float(usdg_lo),
                max_value=float(usdg_hi),
                step=0.2,
                format="%+.1f%%",
                key="scen_global_usd_pct",
            )
        )
        implied_usdg = ref_usdg * (1.0 + global_usd_pct / 100.0)
        st.caption(
            f"Nivel supuesto Dólar Global G6: **`{implied_usdg:.2f}`** "
            "(alza = fortalecimiento global del USD) · "
            f"Rango histórico p01–p99: "
            f"`[{support_eval.evaluate(0.0, 0.0).global_usd_range_p01_p99_pct[0]:+.1f}%, "
            f"{support_eval.evaluate(0.0, 0.0).global_usd_range_p01_p99_pct[1]:+.1f}%]`"
        )

    # Persistir selección fuera de claves de widget para sobrevivir cambios de pestaña multipágina
    st.session_state["_scen_saved_values"] = {
        "scen_horizon": selected_horizon,
        "scen_copper_pct": copper_pct,
        "scen_global_usd_pct": global_usd_pct,
        "scen_model_id": selected_model_id,
        "scen_amount_usd": amount_usd,
    }

    # Evaluar soporte conjunto 2D y modelo condicional en tiempo real
    support = support_eval.evaluate(copper_pct, global_usd_pct)
    model = art.get_model(selected_horizon, selected_model_id)
    uncond_q = art.get_unconditional_quantiles(selected_horizon)
    state_features = {k: float(v) for k, v in state.get("state_features", {}).items()}

    cond_q_ret: tuple[float, float, float] | None = None
    if not support.is_blocked:
        fc = predict_single_conditional_scenario(
            model,
            latest_state=state_features,
            reference_price_clp=ref_clp,
            copper_pct=copper_pct,
            global_usd_pct=global_usd_pct,
        )
        cond_q_ret = (fc.pred_return_q10, fc.pred_return_q50, fc.pred_return_q90)

    card = build_scenario_card(
        scenarios_id=str(man.get("scenarios_id", "scenarios_v1")),
        data_version=str(man.get("data_version", "n/d")),
        model_id=selected_model_id,
        model_name=MODEL_DISPLAY_NAMES[selected_model_id],
        model_version=model.model_version,
        model_generated_at_santiago=str(man.get("generated_at_santiago", "n/d")),
        cutoff_date=cutoff_date_str,
        horizon_obs=selected_horizon,
        reference_price_clp=ref_clp,
        reference_copper_usd_lb=ref_cu,
        reference_global_usd_index=ref_usdg,
        copper_pct=copper_pct,
        global_usd_pct=global_usd_pct,
        support=support,
        conditional_quantiles_return=cond_q_ret,
        unconditional_quantiles_return=uncond_q,
        amount_usd=amount_usd,
    )

    # Sincronizar parámetros reproducibles en la URL sin romper entornos de prueba
    with contextlib.suppress(Exception):
        for k, v in card.to_query_params().items():
            st.query_params[k] = v

    st.divider()
    st.subheader("3. Resultado condicional y control de soporte estadístico 2D")

    status_label = SUPPORT_STATUS_LABELS[support.status]
    if support.status == "supported":
        st.success(f"**{status_label}** — {support.reason}")
    elif support.status == "low_support":
        st.warning(f"**{status_label}** — {support.reason}")
    else:
        err_col, snap_col = st.columns([4, 1.4])
        with err_col:
            st.error(f"**{status_label}** — {support.reason}")
        with snap_col:
            if st.button(
                f"Ajustar al borde ({support.nearest_supported_copper_pct:+.1f}% / "
                f"{support.nearest_supported_global_usd_pct:+.1f}%)",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["scen_pending_update"] = {
                    "scen_copper_pct": float(support.nearest_supported_copper_pct),
                    "scen_global_usd_pct": float(support.nearest_supported_global_usd_pct),
                }
                st.rerun()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Episodios históricos comparables",
        f"{support.n_comparable_obs} / {support.n_total_obs}",
        delta=f"{support.comparable_share_pct:.1f}% del historial",
        delta_color="off",
    )
    k2.metric(
        "Distancia conjunta (Mahalanobis)",
        f"p{support.mahalanobis_percentile:.1f}",
        delta="Dentro de envolvente 2D" if support.inside_convex_hull else "Fuera de envolvente 2D",
        delta_color="off",
    )
    if not support.is_blocked and card.cond_price_q50 is not None:
        assert card.cond_price_q10 is not None and card.cond_price_q90 is not None
        assert card.cond_return_q50_pct is not None
        k3.metric(
            "Mediana condicional q50 (CLP/USD)",
            format_clp(card.cond_price_q50, decimals=2),
            delta=f"{card.cond_return_q50_pct:+.2f}% vs. hoy",
            delta_color="off",
        )
        k4.metric(
            "Banda condicional 80% [q10, q90]",
            f"{format_clp(card.cond_price_q10, decimals=0)} – "
            f"{format_clp(card.cond_price_q90, decimals=0)}",
            delta=f"Ancho: {format_clp(card.cond_price_q90 - card.cond_price_q10, decimals=1)}",
            delta_color="off",
        )
    else:
        k3.metric("Mediana condicional q50", "Bloqueada")
        k4.metric("Banda condicional 80%", "Sin soporte suficiente")

    # Comparación visual incondicional vs. condicional vs. empírico de vecinos
    uncond_prices = (
        (card.uncond_price_q10, card.uncond_price_q50, card.uncond_price_q90)
        if card.uncond_price_q10 is not None
        and card.uncond_price_q50 is not None
        and card.uncond_price_q90 is not None
        else None
    )
    cond_prices = (
        (card.cond_price_q10, card.cond_price_q50, card.cond_price_q90)
        if card.cond_price_q10 is not None
        and card.cond_price_q50 is not None
        and card.cond_price_q90 is not None
        else None
    )
    emp_prices = (
        (card.emp_price_q10, card.emp_price_q50, card.emp_price_q90)
        if card.emp_price_q10 is not None
        and card.emp_price_q50 is not None
        and card.emp_price_q90 is not None
        else None
    )
    st.plotly_chart(
        build_conditional_vs_unconditional_chart(
            reference_price_clp=ref_clp,
            horizon_obs=selected_horizon,
            uncond_prices=uncond_prices,
            cond_prices=cond_prices,
            emp_prices=emp_prices,
            model_label=MODEL_DISPLAY_NAMES[selected_model_id],
            n_comparable=support.n_comparable_obs,
        ),
        use_container_width=True,
    )

    # Puente opcional con Etapa 0 (conversión de monto USD -> CLP bajo el escenario condicional)
    if not support.is_blocked and cond_prices is not None:
        ref_val_clp = amount_usd * ref_clp
        bridge_rows = [
            {
                "Cuantil condicional": label,
                "Tasa condicional (CLP/USD)": format_clp(rate, decimals=2),
                f"Equivalente para {format_usd(amount_usd)}": format_clp(amount_usd * rate),
                "Diferencia vs. hoy (CLP)": format_signed_clp(amount_usd * rate - ref_val_clp),
                "Variación (%)": f"{((rate / ref_clp) - 1.0) * 100.0:+.2f}%",
            }
            for label, rate in (
                ("Escenario bajo (q10)", cond_prices[0]),
                ("Mediana condicional (q50)", cond_prices[1]),
                ("Escenario alto (q90)", cond_prices[2]),
            )
        ]
        st.markdown(
            f"**Impacto ilustrativo para `{format_usd(amount_usd)}` "
            "(conversión sin intereses, spreads ni comisiones):**"
        )
        st.dataframe(pd.DataFrame(bridge_rows), use_container_width=True, hide_index=True)

    # Mapa 2D de soporte conjunto + Superficie 2D enmascarada
    viz_left, viz_right = st.columns(2)
    with viz_left:
        st.plotly_chart(
            build_scenario_support_2d_chart(
                support_eval.episodes_df,
                copper_pct=copper_pct,
                global_usd_pct=global_usd_pct,
                support_status=support.status,
                n_comparable=support.n_comparable_obs,
                horizon_obs=selected_horizon,
                ellipse_95_xy=support_eval.mahalanobis_ellipse_pct(quantile=0.95),
                neighbor_xy=support_eval.neighbor_ellipse_pct(copper_pct, global_usd_pct),
                hull_xy=support_eval.convex_hull_polygon_pct(),
                nearest_supported_xy=(
                    support.nearest_supported_copper_pct,
                    support.nearest_supported_global_usd_pct,
                ),
            ),
            use_container_width=True,
        )
    with viz_right:
        grid_sub = art.response_surface_grid_df.loc[
            (art.response_surface_grid_df["horizon_obs"] == selected_horizon)
            & (art.response_surface_grid_df["model_id"] == selected_model_id)
        ]
        if not grid_sub.empty:
            st.plotly_chart(
                build_conditional_surface_heatmap(
                    grid_sub,
                    copper_pct=copper_pct,
                    global_usd_pct=global_usd_pct,
                    horizon_obs=selected_horizon,
                    model_label=MODEL_DISPLAY_NAMES[selected_model_id],
                ),
                use_container_width=True,
            )

    # Curva 1D de sensibilidad al cobre manteniendo fijo el Dólar Global elegido
    sens_df = _build_copper_sensitivity_curve(
        model,
        support_eval,
        latest_state=state_features,
        reference_price_clp=ref_clp,
        fixed_global_usd_pct=global_usd_pct,
        cu_min=float(cu_lo),
        cu_max=float(cu_hi),
    )
    st.plotly_chart(
        build_conditional_sensitivity_chart(
            sens_df,
            selected_copper_pct=copper_pct,
            fixed_global_usd_pct=global_usd_pct,
            reference_price_clp=ref_clp,
            horizon_obs=selected_horizon,
            model_label=MODEL_DISPLAY_NAMES[selected_model_id],
        ),
        use_container_width=True,
    )

    st.divider()
    st.subheader("4. Episodios históricos comparables que respaldan este escenario")
    events_df = _load_curated_events_index()
    comp_ep = support.comparable_episodes_df
    if not comp_ep.empty:
        ep_rows = [
            {
                "Corte t": str(r.cutoff_date),
                "Objetivo t+h": str(r.target_date),
                "En vecindad": "Sí" if bool(r.within_radius) else "No (más cercano)",
                "Dist. std 2D": f"{float(r.distance_std):.2f}",
                "Δ Cobre (%)": f"{float(r.copper_change_pct):+.2f}%",
                "Δ Dólar Global (%)": f"{float(r.global_usd_change_pct):+.2f}%",
                "Δ USD/CLP real (%)": f"{float(r.clp_change_pct):+.2f}%",
                "USD/CLP t → t+h": (
                    f"{format_clp(r.reference_price_clp, decimals=1)} → "
                    f"{format_clp(r.actual_price_clp, decimals=1)}"
                ),
                "Evento institucional cercano (Etapa 4)": _find_matching_events_label(
                    r.cutoff_date, r.target_date, events_df
                ),
            }
            for r in comp_ep.itertuples(index=False)
        ]
        st.dataframe(pd.DataFrame(ep_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("5. Ficha compartible y reproducible del escenario")
    st.caption(
        f"Hash determinista del escenario: **`{card.scenario_hash}`** · "
        f"Parámetros URL: `?{'&'.join(f'{k}={v}' for k, v in card.to_query_params().items())}`"
    )
    st.code(card.to_markdown(), language="markdown")

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="Descargar ficha del escenario (JSON)",
            data=card.to_json().encode("utf-8"),
            file_name=f"escenario_{card.scenario_hash}.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="Descargar ficha del escenario (CSV)",
            data=card.to_dataframe().to_csv(index=False).encode("utf-8"),
            file_name=f"escenario_{card.scenario_hash}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="Descargar episodios comparables (CSV)",
            data=comp_ep.to_csv(index=False).encode("utf-8"),
            file_name=f"episodios_comparables_{card.scenario_hash}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()
    st.subheader("6. Evaluación retrospectiva transparente (condicional vs. operativo ex ante)")
    st.warning(
        man.get(
            "conditional_retrospective_note",
            "Los modelos condicionales se evalúan retrospectivamente usando valores observados "
            "de cobre y dólar global en [t, t+h]; nunca deben leerse como pronósticos operativos.",
        )
    )

    avail_splits = [
        s
        for s in ("development", "holdout")
        if not art.metrics_overall_df.empty and s in set(art.metrics_overall_df["split"].unique())
    ]
    if avail_splits:
        eval_split = str(
            st.selectbox(
                "Partición cronológica a inspeccionar",
                options=avail_splits,
                format_func=lambda k: SPLIT_LABELS.get(k, k),
                key="scen_eval_split",
            )
        )
        m_sub = art.metrics_overall_df.loc[
            (art.metrics_overall_df["split"] == eval_split)
            & (art.metrics_overall_df["horizon_obs"] == selected_horizon)
        ].sort_values("mean_pinball_loss")

        if not m_sub.empty:
            eval_display = pd.DataFrame(
                [
                    {
                        "Régimen": REGIME_LABELS.get(str(r.regime), str(r.regime)),
                        "Modelo": str(r.model_name),
                        "N obs.": int(r.n_obs),
                        "MAE (CLP)": format_clp(r.mae_clp, decimals=2),
                        "Pinball prom.": f"{r.mean_pinball_loss:.5f}",
                        "Cobertura 80%": f"{r.coverage_80_pct:.1f}%",
                        "Ancho prom. (CLP)": format_clp(r.avg_width_clp, decimals=2),
                    }
                    for r in m_sub.itertuples(index=False)
                ]
            )
            st.dataframe(eval_display, use_container_width=True, hide_index=True)

        comp_sub = art.model_comparison_df.loc[
            (art.model_comparison_df["split"] == eval_split)
            & (art.model_comparison_df["horizon_obs"] == selected_horizon)
        ]
        if not comp_sub.empty:
            cmp_display = pd.DataFrame(
                [
                    {
                        "Comparación": str(r.comparison_label),
                        "N obs.": int(r.n_obs),
                        "Δ Pinball": f"{r.delta_pinball:+.6f}",
                        "IC 95% (block bootstrap)": f"[{r.ci95_low:+.6f}, {r.ci95_high:+.6f}]",
                        "Mejora Pinball": f"{r.pinball_gain_pct:+.2f}%",
                        "Reducción ancho banda": f"{r.width_reduction_pct:+.2f}%",
                        "Veredicto": VERDICT_LABELS.get(str(r.verdict), str(r.verdict)),
                    }
                    for r in comp_sub.itertuples(index=False)
                ]
            )
            st.dataframe(cmp_display, use_container_width=True, hide_index=True)

    # Pendientes descriptivas del modelo lineal condicional
    lin_sens = art.get_linear_sensitivities(selected_horizon)
    if lin_sens:
        cu_beta = lin_sens.get("scenario_copper_return", float("nan"))
        usdg_beta = lin_sens.get("scenario_global_usd_return", float("nan"))
        if math.isfinite(cu_beta) and math.isfinite(usdg_beta):
            st.caption(
                f"Sensibilidades lineales descriptivas en mediana q50 (h={selected_horizon} obs., "
                f"no causales): ante +1% en cobre el retorno mediano condicional cambia ~"
                f"`{cu_beta:+.2f}%`; ante +1% en Dólar Global G6 cambia ~`{usdg_beta:+.2f}%`."
            )

    min_neighbors_cfg = (
        man.get("config", {}).get("support_config", {}).get("min_neighbors_allowed", 5)
    )
    with st.expander("Ficha metodológica — Etapa 6 (Laboratorio de escenarios condicionales)"):
        st.markdown(
            f"""
            - **Fuentes oficiales verificadas (100% API BCCh):**
              - Objetivo: Dólar observado diario `F073.TCO.PRE.Z.D` (`CLP/USD`).
              - Cobre: Precio del cobre refinado BML `F019.PPB.PRE.100.D` (`USD/lb`).
              - Dólar Global (`USDG_BCCH_G6`): media geométrica ponderada G6 (`EUR 57,6%`,
                `JPY 13,6%`, `GBP 11,9%`, `CAD 9,1%`, `SEK 4,2%`, `CHF 3,6%`) sobre paridades
                oficiales `F072.*.USD.N.O.D` (0% peso en CLP para evitar endogeneidad mecánica).
            - **Soporte conjunto 2D y bloqueo anti-extrapolación:** todo escenario requiere al
              menos `{min_neighbors_cfg}` episodios históricos en vecindad estandarizada 2D y
              pertenecer al soporte conjunto (`ConvexHull` / Mahalanobis). Fuera de soporte se
              bloquea la extrapolación numérica.
            - **Separación de regímenes:** el backtest evalúa separadamente modelos operativos
              ex ante (rezagos conocidos en `t`) y modelos condicionales retrospectivos (escenario
              ex post en `[t, t+h]`), con el mismo corte `development <= 2024-12-31`, embargo `h`
              y cero tuning en `holdout`.
            - **Límite de interpretación:** {NON_CAUSAL_SCENARIO_DISCLAIMER} Ver
              `docs/metodologia_escenarios.md`.
            """
        )


if __name__ == "__main__":
    main()
