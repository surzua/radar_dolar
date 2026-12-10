"""Motor de experimento Ablation (Etapa 5): Baseline vs. Financieras vs. Financieras + Texto.

Garantías metodológicas (sección 9 del roadmap):
- Mismos cortes cronológicos, embargo de ``h`` observaciones y separación ``development`` /
  ``holdout`` que las Etapas 2 y 3; cero tuning sobre ``holdout``.
- Features textuales unidas exclusivamente por disponibilidad efectiva (``available_at <= corte``).
- Incertidumbre estimada mediante *moving block bootstrap* (bloque >= ``h``) para no asumir
  independencia entre ventanas solapadas.
- Conclusión explícita tanto si el texto mejora como si no mejora, acompañada de advertencia
  visible sobre posible conocimiento posterior en resultados retrospectivos.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from radar_dolar.config import BCCH_USD_OBSERVADO_SERIES_ID, DEFAULT_HORIZONS_OBS
from radar_dolar.evaluation.calibration import compute_binary_classification_metrics
from radar_dolar.evaluation.metrics import compute_metrics_frame
from radar_dolar.evaluation.probabilistic_backtest import _assign_split, _build_refit_schedule
from radar_dolar.features.probabilistic import (
    ACTIVE_FEATURE_COLUMNS,
    MIN_FEATURE_HISTORY_OBS,
    build_causal_feature_matrix,
)
from radar_dolar.features.textual import (
    TEXTUAL_FEATURE_COLUMNS,
    build_causal_textual_feature_matrix,
)
from radar_dolar.forecasts import (
    EmpiricalShockRateBaseline,
    GarchVolatilityModel,
    LightGBMQuantileConfig,
    LightGBMQuantileModel,
    LightGBMShockClassifier,
    NaiveZeroReturnBenchmark,
    ShockClassifierConfig,
    select_alert_threshold_on_dev,
)

DEFAULT_ABLATION_CONFIG_PATH = Path("configs/ablation_v1.toml")

RETROSPECTIVE_KNOWLEDGE_WARNING = (
    "Advertencia sobre conocimiento posterior: los modelos de lenguaje preentrenados pueden "
    "contener memoria de episodios históricos, por lo que una mejora retrospectiva no demuestra "
    "disponibilidad real de la señal en tiempo real. La validación estricta requiere acumular "
    "observaciones en el registro prospectivo congelado antes del cierre."
)


@dataclass(frozen=True)
class AblationConfig:
    """Configuración congelada del experimento Ablation de Etapa 5."""

    ablation_id: str = "ablation_v1"
    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID
    prompt_version: str = "extraction_v1"
    prompt_path: Path = Path("configs/prompts/extraction_v1.md")
    horizons_obs: tuple[int, ...] = DEFAULT_HORIZONS_OBS
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    rolling_window_obs: int = 252
    min_warmup_obs: int = 252
    refit_step_obs: int = 21
    development_end_date: date = date(2024, 12, 31)
    shock_horizon_obs: int = 5
    shock_threshold_return: float = 0.02
    bootstrap_replicates: int = 400
    bootstrap_seed: int = 42
    manual_extractions_path: Path = Path("data/events/extractions_manual.jsonl")
    audit_sample_path: Path = Path("data/events/audit_sample_v1.jsonl")
    prospective_ledger_path: Path = Path("artifacts/prospective_ledger/frozen_extractions.jsonl")
    max_llm_batch_size: int = 50
    max_llm_cost_usd: float = 0.50
    allowed_third_party_sources: tuple[str, ...] = (
        "fed_fomc_curated",
        "fed_monetary_rss",
        "fed_speeches_rss",
    )
    lgbm_config: LightGBMQuantileConfig = LightGBMQuantileConfig()
    shock_config: ShockClassifierConfig = ShockClassifierConfig()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["development_end_date"] = self.development_end_date.isoformat()
        payload["horizons_obs"] = list(self.horizons_obs)
        payload["quantiles"] = list(self.quantiles)
        payload["prompt_path"] = str(self.prompt_path)
        payload["manual_extractions_path"] = str(self.manual_extractions_path)
        payload["audit_sample_path"] = str(self.audit_sample_path)
        payload["prospective_ledger_path"] = str(self.prospective_ledger_path)
        payload["allowed_third_party_sources"] = list(self.allowed_third_party_sources)
        return payload


@dataclass(frozen=True)
class AblationResult:
    """Resultado completo del experimento Ablation con incertidumbre por bloques."""

    config: AblationConfig
    data_version: str
    predictions_df: pd.DataFrame
    metrics_overall_df: pd.DataFrame
    ablation_comparison_df: pd.DataFrame
    shock_metrics_df: pd.DataFrame
    shock_comparison_df: pd.DataFrame
    embargo_counts: dict[int, int]


def load_ablation_config(path: Path = DEFAULT_ABLATION_CONFIG_PATH) -> AblationConfig:
    """Carga la configuración congelada de Etapa 5 desde TOML."""
    if not path.exists():
        return AblationConfig()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return AblationConfig(
        ablation_id=str(data.get("ablation_id", "ablation_v1")),
        series_id=str(data.get("series_id", BCCH_USD_OBSERVADO_SERIES_ID)),
        prompt_version=str(data.get("prompt_version", "extraction_v1")),
        prompt_path=Path(str(data.get("prompt_path", "configs/prompts/extraction_v1.md"))),
        horizons_obs=tuple(int(h) for h in data.get("horizons_obs", DEFAULT_HORIZONS_OBS)),
        quantiles=tuple(float(q) for q in data.get("quantiles", (0.10, 0.50, 0.90))),
        rolling_window_obs=int(data.get("rolling_window_obs", 252)),
        min_warmup_obs=int(data.get("min_warmup_obs", 252)),
        refit_step_obs=int(data.get("refit_step_obs", 21)),
        development_end_date=date.fromisoformat(
            str(data.get("development_end_date", "2024-12-31"))
        ),
        shock_horizon_obs=int(data.get("shock_horizon_obs", 5)),
        shock_threshold_return=float(data.get("shock_threshold_return", 0.02)),
        bootstrap_replicates=int(data.get("bootstrap_replicates", 400)),
        bootstrap_seed=int(data.get("bootstrap_seed", 42)),
        manual_extractions_path=Path(
            str(data.get("manual_extractions_path", "data/events/extractions_manual.jsonl"))
        ),
        audit_sample_path=Path(
            str(data.get("audit_sample_path", "data/events/audit_sample_v1.jsonl"))
        ),
        prospective_ledger_path=Path(
            str(
                data.get(
                    "prospective_ledger_path",
                    "artifacts/prospective_ledger/frozen_extractions.jsonl",
                )
            )
        ),
        max_llm_batch_size=int(data.get("max_llm_batch_size", 50)),
        max_llm_cost_usd=float(data.get("max_llm_cost_usd", 0.50)),
        allowed_third_party_sources=tuple(
            str(s)
            for s in data.get(
                "allowed_third_party_sources",
                ("fed_fomc_curated", "fed_monetary_rss", "fed_speeches_rss"),
            )
        ),
    )


def _row_mean_pinball(df: pd.DataFrame) -> np.ndarray:
    y = df["actual_return"].to_numpy(dtype=float)
    losses = np.zeros_like(y)
    for col, q in (("pred_return_q10", 0.10), ("pred_return_q50", 0.50), ("pred_return_q90", 0.90)):
        diff = y - df[col].to_numpy(dtype=float)
        losses += np.maximum(q * diff, (q - 1.0) * diff)
    return losses / 3.0


def moving_block_bootstrap_diff_ci(
    loss_candidate: np.ndarray,
    loss_reference: np.ndarray,
    *,
    block_size: int,
    n_replicates: int = 400,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Calcula diferencia ``mean(candidate - reference)`` e IC 95% por block bootstrap.

    Un valor negativo indica que ``candidate`` reduce la pérdida respecto a ``reference``.
    Usar bloques de tamaño >= ``horizon_obs`` respeta la autocorrelación de ventanas solapadas.
    """
    a = np.asarray(loss_candidate, dtype=float)
    b = np.asarray(loss_reference, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a[valid] - b[valid]
    n = diff.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")

    point = float(np.mean(diff))
    if n < 5:
        return point, point, point

    blk = max(1, min(int(block_size), n))
    n_blocks = int(math.ceil(n / blk))
    rng = np.random.default_rng(seed)

    # Circular block bootstrap sobre diferencias pareadas
    boot_means = np.empty(max(50, n_replicates), dtype=float)
    offsets = np.arange(blk)
    for rep in range(boot_means.size):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).reshape(-1)[:n] % n
        boot_means[rep] = float(np.mean(diff[idx]))

    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    return point, float(ci_low), float(ci_high)


def _classify_ablation_verdict(delta: float, ci_low: float, ci_high: float) -> str:
    if not (math.isfinite(delta) and math.isfinite(ci_low) and math.isfinite(ci_high)):
        return "sin_datos_suficientes"
    if ci_high < 0.0:
        return "mejora_significativa_ic95"
    if ci_low > 0.0:
        return "empeora_significativamente_ic95"
    return "sin_diferencia_concluyente"


def run_ablation_experiment(
    series_df: pd.DataFrame,
    extractions_df: pd.DataFrame,
    *,
    config: AblationConfig | None = None,
    data_version: str | None = None,
) -> AblationResult:
    """Compara Baseline, Financieras y Financieras + Texto en los mismos cortes con embargo."""
    cfg = config or AblationConfig()
    if series_df.empty:
        msg = "La serie histórica está vacía; no se puede ejecutar el experimento ablation."
        raise ValueError(msg)

    work = series_df.copy()
    work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.date
    work = (
        work.drop_duplicates(subset=["observation_date"], keep="last")
        .sort_values("observation_date", ascending=True)
        .reset_index(drop=True)
    )

    resolved_data_version = (
        data_version
        if data_version is not None
        else (
            str(work["version"].iloc[-1])
            if "version" in work.columns and not work["version"].isna().all()
            else "unknown"
        )
    )

    fin_df = build_causal_feature_matrix(work)
    txt_df = build_causal_textual_feature_matrix(work, extractions_df)
    dates = fin_df["observation_date"].to_numpy()
    prices = fin_df["value"].to_numpy(dtype=float)
    daily_returns = np.concatenate([[np.nan], np.diff(np.log(prices))])

    x_fin = fin_df[list(ACTIVE_FEATURE_COLUMNS)].to_numpy(dtype=float)
    x_txt = txt_df[list(TEXTUAL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    x_comb = np.hstack([x_fin, x_txt])
    combined_feature_names = ACTIVE_FEATURE_COLUMNS + TEXTUAL_FEATURE_COLUMNS
    valid_mask = np.all(np.isfinite(x_comb), axis=1)
    has_recent_event_20d = txt_df["evt_count_20d"].to_numpy(dtype=float) > 0.0
    daily_evt_count = txt_df["evt_count_1d"].to_numpy(dtype=float)
    n_total = len(prices)

    dev_indices = np.where(dates <= cfg.development_end_date)[0]
    dev_end_idx = int(dev_indices[-1]) if dev_indices.size > 0 else -1

    rw_bench = NaiveZeroReturnBenchmark(rolling_window_obs=cfg.rolling_window_obs)

    # Preajustar GARCH(1,1)-t en una sola pasada por bloque
    min_h = min(cfg.horizons_obs)
    base_first = max(cfg.min_warmup_obs, MIN_FEATURE_HISTORY_OBS + 40) + min_h - 1
    garch_anchors = (
        _build_refit_schedule(base_first, n_total, cfg.refit_step_obs, dev_end_idx)
        if base_first < n_total
        else []
    )
    garch_by_cutoff: dict[int, tuple[GarchVolatilityModel, float]] = {}
    for a_idx, start_c in enumerate(garch_anchors):
        end_c_excl = garch_anchors[a_idx + 1] if a_idx + 1 < len(garch_anchors) else n_total
        garch = GarchVolatilityModel(max_fit_window_obs=1260).fit(daily_returns[: start_c + 1])
        sigma2 = garch.next_step_variance(daily_returns[: start_c + 1])
        garch_by_cutoff[start_c] = (garch, sigma2)
        assert garch.params_ is not None
        pg = garch.params_
        for c in range(start_c + 1, end_c_excl):
            rc = daily_returns[c]
            r2c = float(rc * rc) if math.isfinite(rc) else sigma2
            sigma2 = max(pg.omega + pg.alpha * r2c + pg.beta * sigma2, 1e-10)
            garch_by_cutoff[c] = (garch, sigma2)

    records: list[dict[str, Any]] = []
    embargo_counts: dict[int, int] = {}

    for horizon in cfg.horizons_obs:
        if n_total <= horizon:
            embargo_counts[horizon] = 0
            continue
        horizon_returns = np.log(prices[horizon:] / prices[:-horizon])
        first_cutoff = max(cfg.min_warmup_obs, MIN_FEATURE_HISTORY_OBS + 40) + horizon - 1
        if first_cutoff >= n_total:
            embargo_counts[horizon] = 0
            continue

        anchors = _build_refit_schedule(first_cutoff, n_total, cfg.refit_step_obs, dev_end_idx)
        embargo_cnt = 0

        for a_idx, start_c in enumerate(anchors):
            end_c_excl = anchors[a_idx + 1] if a_idx + 1 < len(anchors) else n_total
            matured_end_excl = start_c - horizon + 1
            tr_idx = np.arange(0, matured_end_excl)
            tr_idx = tr_idx[valid_mask[tr_idx]]

            fin_model: LightGBMQuantileModel | None = None
            comb_model: LightGBMQuantileModel | None = None
            if tr_idx.size >= 30:
                fin_model = LightGBMQuantileModel(config=cfg.lgbm_config).fit(
                    x_fin[tr_idx],
                    horizon_returns[tr_idx],
                    feature_names=ACTIVE_FEATURE_COLUMNS,
                )
                comb_model = LightGBMQuantileModel(config=cfg.lgbm_config).fit(
                    x_comb[tr_idx],
                    horizon_returns[tr_idx],
                    feature_names=combined_feature_names,
                )

            block_cutoffs = np.arange(start_c, end_c_excl)
            block_prices = prices[block_cutoffs]
            fin_batch = (
                fin_model.predict_batch(x_fin[block_cutoffs], block_prices) if fin_model else None
            )
            comb_batch = (
                comb_model.predict_batch(x_comb[block_cutoffs], block_prices)
                if comb_model
                else None
            )

            for local_i, c_np in enumerate(block_cutoffs):
                c_idx = int(c_np)
                target_idx = c_idx + horizon
                is_matured = target_idx < n_total
                split = _assign_split(
                    cutoff_idx=c_idx, target_idx=target_idx, dev_end_idx=dev_end_idx
                )
                if split == "embargo" and is_matured:
                    embargo_cnt += 1

                ref_price = float(prices[c_idx])
                cutoff_date = dates[c_idx]
                target_date = dates[target_idx] if is_matured else None
                actual_price = float(prices[target_idx]) if is_matured else float("nan")
                actual_ret = (
                    float(math.log(actual_price / ref_price)) if is_matured else float("nan")
                )
                past_matured = horizon_returns[: c_idx - horizon + 1]

                base_fields = {
                    "ablation_id": cfg.ablation_id,
                    "data_version": resolved_data_version,
                    "horizon_obs": horizon,
                    "cutoff_index": c_idx,
                    "cutoff_date": cutoff_date,
                    "target_date": target_date,
                    "cutoff_year": cutoff_date.year,
                    "split": split,
                    "is_matured": is_matured,
                    "reference_price_clp": ref_price,
                    "actual_price_clp": actual_price,
                    "actual_return": actual_ret,
                    "has_recent_event_20d": bool(has_recent_event_20d[c_idx]),
                    "daily_event_count": float(daily_evt_count[c_idx]),
                }

                # 1. Baseline RW
                bfc = rw_bench.predict(
                    reference_price_clp=ref_price,
                    past_matured_returns=past_matured,
                )
                records.append(
                    {
                        **base_fields,
                        "arm": "baseline",
                        "model_id": "baseline_rw",
                        "model_name": "Baseline: Nivel sin cambio (RW)",
                        "pred_return_q10": bfc.pred_return_q10,
                        "pred_return_q50": bfc.pred_return_q50,
                        "pred_return_q90": bfc.pred_return_q90,
                        "pred_price_q10": bfc.pred_price_q10,
                        "pred_price_q50": bfc.pred_price_q50,
                        "pred_price_q90": bfc.pred_price_q90,
                    }
                )

                # 2. Baseline GARCH-t
                g_entry = garch_by_cutoff.get(c_idx)
                if g_entry is not None:
                    g_model, sig2 = g_entry
                    gfc = g_model.predict_from_variance(
                        reference_price_clp=ref_price,
                        sigma2_1=sig2,
                        horizon_obs=horizon,
                    )
                    records.append(
                        {
                            **base_fields,
                            "arm": "baseline",
                            "model_id": "baseline_garch_t",
                            "model_name": "Baseline estadístico: GARCH(1,1)-t",
                            "pred_return_q10": gfc.pred_return_q10,
                            "pred_return_q50": gfc.pred_return_q50,
                            "pred_return_q90": gfc.pred_return_q90,
                            "pred_price_q10": gfc.pred_price_q10,
                            "pred_price_q50": gfc.pred_price_q50,
                            "pred_price_q90": gfc.pred_price_q90,
                        }
                    )

                # 3. Financieras (LightGBM sin texto)
                if fin_batch is not None and valid_mask[c_idx]:
                    ffc = fin_batch[local_i]
                    records.append(
                        {
                            **base_fields,
                            "arm": "financial_only",
                            "model_id": "lgbm_financial_only",
                            "model_name": "Financieras (LightGBM cuantílico)",
                            "pred_return_q10": ffc.pred_return_q10,
                            "pred_return_q50": ffc.pred_return_q50,
                            "pred_return_q90": ffc.pred_return_q90,
                            "pred_price_q10": ffc.pred_price_q10,
                            "pred_price_q50": ffc.pred_price_q50,
                            "pred_price_q90": ffc.pred_price_q90,
                        }
                    )

                # 4. Financieras + Texto (LightGBM con features textuales causales)
                if comb_batch is not None and valid_mask[c_idx]:
                    cfc = comb_batch[local_i]
                    records.append(
                        {
                            **base_fields,
                            "arm": "financial_plus_text",
                            "model_id": "lgbm_financial_plus_text",
                            "model_name": "Financieras + Texto (LightGBM cuantílico)",
                            "pred_return_q10": cfc.pred_return_q10,
                            "pred_return_q50": cfc.pred_return_q50,
                            "pred_return_q90": cfc.pred_return_q90,
                            "pred_price_q10": cfc.pred_price_q10,
                            "pred_price_q50": cfc.pred_price_q50,
                            "pred_price_q90": cfc.pred_price_q90,
                        }
                    )

        embargo_counts[horizon] = embargo_cnt

    preds_df = pd.DataFrame(records)
    metrics_overall_df = compute_metrics_frame(
        preds_df,
        group_cols=("split", "horizon_obs", "arm", "model_id", "model_name"),
    )

    # Comparación pareada con block bootstrap (financieras+texto vs. financieras y vs. baseline RW)
    comp_rows: list[dict[str, Any]] = []
    matured = preds_df.loc[preds_df["is_matured"] & (preds_df["split"] != "embargo")]
    for (split, horizon_obs), grp in matured.groupby(["split", "horizon_obs"], sort=True):
        sub_fin = grp.loc[grp["model_id"] == "lgbm_financial_only"].sort_values("cutoff_index")
        sub_txt = grp.loc[grp["model_id"] == "lgbm_financial_plus_text"].sort_values("cutoff_index")
        sub_rw = grp.loc[grp["model_id"] == "baseline_rw"].sort_values("cutoff_index")

        common_idx = sorted(
            set(sub_fin["cutoff_index"])
            & set(sub_txt["cutoff_index"])
            & set(sub_rw["cutoff_index"])
        )
        if not common_idx:
            continue

        sub_fin = sub_fin.set_index("cutoff_index").loc[common_idx]
        sub_txt = sub_txt.set_index("cutoff_index").loc[common_idx]
        sub_rw = sub_rw.set_index("cutoff_index").loc[common_idx]

        pb_fin = _row_mean_pinball(sub_fin)
        pb_txt = _row_mean_pinball(sub_txt)
        pb_rw = _row_mean_pinball(sub_rw)

        d_fin, lo_fin, hi_fin = moving_block_bootstrap_diff_ci(
            pb_txt,
            pb_fin,
            block_size=max(1, int(horizon_obs)),
            n_replicates=cfg.bootstrap_replicates,
            seed=cfg.bootstrap_seed + int(horizon_obs),
        )
        d_rw, lo_rw, hi_rw = moving_block_bootstrap_diff_ci(
            pb_txt,
            pb_rw,
            block_size=max(1, int(horizon_obs)),
            n_replicates=cfg.bootstrap_replicates,
            seed=cfg.bootstrap_seed + 100 + int(horizon_obs),
        )

        n_events_split = int(sub_txt["daily_event_count"].sum())
        pct_with_evt = float(sub_txt["has_recent_event_20d"].mean() * 100.0)

        comp_rows.append(
            {
                "split": str(split),
                "horizon_obs": int(horizon_obs),
                "n_obs": len(common_idx),
                "n_events_in_split": n_events_split,
                "pct_cutoffs_with_event_20d": pct_with_evt,
                "pinball_baseline_rw": float(np.mean(pb_rw)),
                "pinball_financial_only": float(np.mean(pb_fin)),
                "pinball_financial_plus_text": float(np.mean(pb_txt)),
                "delta_pinball_vs_financial": d_fin,
                "ci95_low_vs_financial": lo_fin,
                "ci95_high_vs_financial": hi_fin,
                "verdict_vs_financial": _classify_ablation_verdict(d_fin, lo_fin, hi_fin),
                "delta_pinball_vs_baseline_rw": d_rw,
                "ci95_low_vs_baseline_rw": lo_rw,
                "ci95_high_vs_baseline_rw": hi_rw,
                "verdict_vs_baseline_rw": _classify_ablation_verdict(d_rw, lo_rw, hi_rw),
                "retrospective_warning": RETROSPECTIVE_KNOWLEDGE_WARNING,
            }
        )

    ablation_comp_df = pd.DataFrame(comp_rows)

    # Ablation del clasificador de shocks (|r_5d| > umbral)
    shock_metrics_df, shock_comp_df = _run_shock_ablation(
        cfg=cfg,
        dates=dates,
        prices=prices,
        x_fin=x_fin,
        x_comb=x_comb,
        valid_mask=valid_mask,
        dev_end_idx=dev_end_idx,
        daily_evt_count=daily_evt_count,
    )

    return AblationResult(
        config=cfg,
        data_version=resolved_data_version,
        predictions_df=preds_df,
        metrics_overall_df=metrics_overall_df,
        ablation_comparison_df=ablation_comp_df,
        shock_metrics_df=shock_metrics_df,
        shock_comparison_df=shock_comp_df,
        embargo_counts=embargo_counts,
    )


def _run_shock_ablation(
    *,
    cfg: AblationConfig,
    dates: np.ndarray,
    prices: np.ndarray,
    x_fin: np.ndarray,
    x_comb: np.ndarray,
    valid_mask: np.ndarray,
    dev_end_idx: int,
    daily_evt_count: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = cfg.shock_horizon_obs
    th = cfg.shock_threshold_return
    n_total = len(prices)
    if n_total <= h:
        return pd.DataFrame(), pd.DataFrame()

    h_ret = np.log(prices[h:] / prices[:-h])
    labels = (np.abs(h_ret) > th).astype(int)
    first_c = max(cfg.min_warmup_obs, MIN_FEATURE_HISTORY_OBS + 40) + h - 1
    if first_c >= n_total:
        return pd.DataFrame(), pd.DataFrame()

    anchors = _build_refit_schedule(first_c, n_total, cfg.refit_step_obs, dev_end_idx)
    emp = EmpiricalShockRateBaseline(rolling_window_obs=cfg.rolling_window_obs)
    clf_fin = LightGBMShockClassifier(horizon_obs=h, config=cfg.shock_config)
    clf_txt = LightGBMShockClassifier(horizon_obs=h, config=cfg.shock_config)

    rows: list[dict[str, Any]] = []
    for a_idx, start_c in enumerate(anchors):
        end_c_excl = anchors[a_idx + 1] if a_idx + 1 < len(anchors) else n_total
        tr_idx = np.arange(0, start_c - h + 1)
        tr_idx = tr_idx[valid_mask[tr_idx]]
        if tr_idx.size < 40:
            continue

        y_tr = labels[tr_idx]
        emp.fit(x_fin[tr_idx], y_tr)
        clf_fin.fit(x_fin[tr_idx], y_tr)
        clf_txt.fit(x_comb[tr_idx], y_tr)

        pred_c = np.arange(start_c, end_c_excl)
        pred_c = pred_c[valid_mask[pred_c]]
        if pred_c.size == 0:
            continue

        p_emp = emp.predict_proba(x_fin[pred_c])
        p_fin = clf_fin.predict_proba(x_fin[pred_c])
        p_txt = clf_txt.predict_proba(x_comb[pred_c])

        for li, c_np in enumerate(pred_c):
            c_idx = int(c_np)
            t_idx = c_idx + h
            is_matured = t_idx < n_total
            split = _assign_split(cutoff_idx=c_idx, target_idx=t_idx, dev_end_idx=dev_end_idx)
            actual = int(labels[c_idx]) if is_matured else -1
            for arm, mid, mname, prob in (
                ("baseline", "empirical_shock_rate", "Baseline: Tasa histórica móvil", p_emp[li]),
                (
                    "financial_only",
                    "lgbm_shock_financial",
                    "Financieras (LightGBM shocks)",
                    p_fin[li],
                ),
                (
                    "financial_plus_text",
                    "lgbm_shock_financial_plus_text",
                    "Financieras + Texto (LightGBM shocks)",
                    p_txt[li],
                ),
            ):
                rows.append(
                    {
                        "split": split,
                        "is_matured": is_matured,
                        "cutoff_index": c_idx,
                        "cutoff_date": dates[c_idx],
                        "arm": arm,
                        "model_id": mid,
                        "model_name": mname,
                        "pred_shock_prob": float(prob),
                        "actual_shock": actual,
                        "daily_event_count": float(daily_evt_count[c_idx]),
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    dev_m = df.loc[df["is_matured"] & (df["split"] == "development")]
    dev_th: dict[str, float] = {}
    for mid, grp in dev_m.groupby("model_id", sort=True):
        dev_th[str(mid)] = select_alert_threshold_on_dev(
            grp["actual_shock"].to_numpy(dtype=int),
            grp["pred_shock_prob"].to_numpy(dtype=float),
        )

    matured = df.loc[df["is_matured"] & (df["split"] != "embargo")]
    base_brier: dict[str, float] = {}
    for sp, sgrp in matured.groupby("split", sort=True):
        emp_sub = sgrp.loc[sgrp["model_id"] == "empirical_shock_rate"]
        if not emp_sub.empty:
            base_brier[str(sp)] = float(
                np.mean(
                    (emp_sub["pred_shock_prob"].to_numpy() - emp_sub["actual_shock"].to_numpy())
                    ** 2
                )
            )

    metric_rows: list[dict[str, Any]] = []
    for (sp, arm, mid, mname), grp in matured.groupby(
        ["split", "arm", "model_id", "model_name"], sort=True
    ):
        m = compute_binary_classification_metrics(
            grp["actual_shock"].to_numpy(dtype=int),
            grp["pred_shock_prob"].to_numpy(dtype=float),
            decision_threshold=dev_th.get(str(mid), 0.25),
            baseline_brier=base_brier.get(str(sp)),
        )
        metric_rows.append(
            {"split": str(sp), "arm": str(arm), "model_id": str(mid), "model_name": str(mname), **m}
        )

    comp_rows: list[dict[str, Any]] = []
    for sp, sgrp in matured.groupby("split", sort=True):
        fin_g = sgrp.loc[sgrp["model_id"] == "lgbm_shock_financial"].sort_values("cutoff_index")
        txt_g = sgrp.loc[sgrp["model_id"] == "lgbm_shock_financial_plus_text"].sort_values(
            "cutoff_index"
        )
        common = sorted(set(fin_g["cutoff_index"]) & set(txt_g["cutoff_index"]))
        if not common:
            continue
        fin_g = fin_g.set_index("cutoff_index").loc[common]
        txt_g = txt_g.set_index("cutoff_index").loc[common]
        b_fin = (fin_g["pred_shock_prob"].to_numpy() - fin_g["actual_shock"].to_numpy()) ** 2
        b_txt = (txt_g["pred_shock_prob"].to_numpy() - txt_g["actual_shock"].to_numpy()) ** 2
        d, lo, hi = moving_block_bootstrap_diff_ci(
            b_txt,
            b_fin,
            block_size=max(1, h),
            n_replicates=cfg.bootstrap_replicates,
            seed=cfg.bootstrap_seed + 500,
        )
        comp_rows.append(
            {
                "split": str(sp),
                "horizon_obs": h,
                "n_obs": len(common),
                "brier_financial_only": float(np.mean(b_fin)),
                "brier_financial_plus_text": float(np.mean(b_txt)),
                "delta_brier_vs_financial": d,
                "ci95_low": lo,
                "ci95_high": hi,
                "verdict_vs_financial": _classify_ablation_verdict(d, lo, hi),
            }
        )

    return pd.DataFrame(metric_rows), pd.DataFrame(comp_rows)
