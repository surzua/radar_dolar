"""Pipeline reproducible de artefactos para el Laboratorio de escenarios (Etapa 6).

Persiste atómicamente tablas compactas en Parquet y modelos condicionales serializados
en JSON/UTF-8 (sin ``pickle``) en ``artifacts/scenarios_v1/`` para servir la página
interactiva en Streamlit Community Cloud con latencia sub-10 ms y degradación controlada.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd

from radar_dolar.config import DEFAULT_CUTOFF_HOUR, DEFAULT_TIMEZONE
from radar_dolar.evaluation.conditional_backtest import (
    CONDITIONAL_RETROSPECTIVE_NOTE,
    ConditionalBacktestResult,
    ScenariosConfig,
    load_scenarios_config,
    run_conditional_scenario_backtest,
)
from radar_dolar.ingestion import (
    BCCH_COPPER_SOURCE_NAME,
    GLOBAL_USD_SOURCE_NAME,
    BCChCredentials,
    get_exogenous_panel_with_fallback,
)
from radar_dolar.pipelines.ingest_bcch import (
    DEFAULT_HISTORY_START_DATE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    HistoryLoadOutcome,
    get_usd_clp_history_with_fallback,
)
from radar_dolar.scenarios.conditional_models import (
    ConditionalModelType,
    LightGBMConditionalModel,
    LinearQuantileConditionalModel,
)
from radar_dolar.scenarios.support import ScenarioSupportEvaluator, SupportConfig

DEFAULT_SCENARIOS_ARTIFACTS_DIR = Path("artifacts/scenarios_v1")

SCENARIO_PARQUET_FILES: dict[str, str] = {
    "metrics_overall": "metrics_overall.parquet",
    "metrics_by_year": "metrics_by_year.parquet",
    "model_comparison": "model_comparison.parquet",
    "historical_episodes": "historical_episodes.parquet",
    "unconditional_latest": "unconditional_latest.parquet",
    "response_surface_grid": "response_surface_grid.parquet",
}
SCENARIO_MODELS_FILE = "conditional_models.json"
SCENARIO_MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class ScenarioArtifacts:
    """Conjunto completo de artefactos precalculados de Etapa 6."""

    metrics_overall_df: pd.DataFrame
    metrics_by_year_df: pd.DataFrame
    model_comparison_df: pd.DataFrame
    historical_episodes_df: pd.DataFrame
    unconditional_latest_df: pd.DataFrame
    response_surface_grid_df: pd.DataFrame
    models_payload: dict[str, Any]
    manifest: dict[str, Any]

    @property
    def latest_state(self) -> dict[str, Any]:
        return dict(self.models_payload.get("latest_state", {}))

    @property
    def available_horizons(self) -> list[int]:
        raw = self.models_payload.get("models_by_horizon", {})
        return sorted(int(k) for k in raw)

    def get_model(self, horizon_obs: int, model_id: str) -> ConditionalModelType:
        """Deserializa desde JSON/texto el modelo condicional para ``(horizon_obs, model_id)``."""
        h_key = str(int(horizon_obs))
        h_models = self.models_payload.get("models_by_horizon", {}).get(h_key)
        if not h_models or model_id not in h_models:
            msg = f"Modelo condicional no encontrado para h={horizon_obs}, model_id={model_id!r}."
            raise KeyError(msg)
        payload = h_models[model_id]
        if model_id == "conditional_linear_qr":
            return LinearQuantileConditionalModel.from_dict(payload)
        if model_id == "conditional_lgbm_qr":
            return LightGBMConditionalModel.from_dict(payload)
        msg = f"Tipo de modelo condicional no soportado: {model_id!r}"
        raise ValueError(msg)

    def get_linear_sensitivities(self, horizon_obs: int) -> dict[str, float]:
        h_models = self.models_payload.get("models_by_horizon", {}).get(str(int(horizon_obs)), {})
        return dict(h_models.get("linear_median_sensitivities", {}))

    def get_support_evaluator(self, horizon_obs: int) -> ScenarioSupportEvaluator:
        """Construye el evaluador de soporte conjunto 2D sobre episodios maduros de ``h``."""
        ep_h = self.historical_episodes_df.loc[
            self.historical_episodes_df["horizon_obs"] == int(horizon_obs)
        ].copy()
        sup_raw = self.manifest.get("config", {}).get("support_config", {})
        sup_cfg = SupportConfig(
            neighbor_radius_std=float(sup_raw.get("neighbor_radius_std", 0.75)),
            min_neighbors_allowed=int(sup_raw.get("min_neighbors_allowed", 5)),
            high_support_neighbors=int(sup_raw.get("high_support_neighbors", 25)),
            high_support_mahalanobis_quantile=float(
                sup_raw.get("high_support_mahalanobis_quantile", 0.95)
            ),
            max_mahalanobis_quantile=float(sup_raw.get("max_mahalanobis_quantile", 0.995)),
            max_comparable_examples=int(sup_raw.get("max_comparable_examples", 15)),
        )
        return ScenarioSupportEvaluator(ep_h, config=sup_cfg)

    def get_unconditional_quantiles(self, horizon_obs: int) -> tuple[float, float, float] | None:
        """Retorna cuantiles incondicionales (q10, q50, q90) de retorno al último corte."""
        if self.unconditional_latest_df.empty:
            return None
        sub = self.unconditional_latest_df.loc[
            self.unconditional_latest_df["horizon_obs"] == int(horizon_obs)
        ]
        if sub.empty:
            return None
        row = sub.iloc[0]
        return (
            float(row["pred_return_q10"]),
            float(row["pred_return_q50"]),
            float(row["pred_return_q90"]),
        )


@dataclass(frozen=True)
class ScenariosLoadOutcome:
    """Resultado explícito de carga o recálculo del pipeline de Etapa 6."""

    artifacts: ScenarioArtifacts | None
    mode: Literal["live", "precomputed", "cached_fallback", "unavailable"]
    message: str
    error_detail: str | None = None


def _build_manifest(
    result: ConditionalBacktestResult,
    *,
    panel_metadata: dict[str, Any],
    timezone: str,
    generated_at_utc: datetime,
) -> dict[str, Any]:
    now_utc = generated_at_utc.astimezone(UTC)
    now_local = now_utc.astimezone(ZoneInfo(timezone))
    st = result.latest_state

    return {
        "schema_version": 1,
        "scenarios_id": result.config.scenarios_id,
        "data_version": result.data_version,
        "generated_at_utc": now_utc.isoformat(),
        "generated_at_santiago": now_local.isoformat(),
        "timezone": timezone,
        "latest_cutoff_date": st.get("cutoff_date"),
        "latest_reference_price_clp": st.get("reference_price_clp"),
        "latest_reference_copper_usd_lb": st.get("reference_copper_usd_lb"),
        "latest_reference_global_usd_index": st.get("reference_global_usd_index"),
        "recommended_model_by_horizon": st.get("recommended_model_by_horizon", {}),
        "n_train_obs_by_horizon": st.get("n_train_obs_by_horizon", {}),
        "trained_through_target_date_by_horizon": st.get(
            "trained_through_target_date_by_horizon", {}
        ),
        "sources": {
            "usd_clp": result.config.series_id,
            "copper": result.config.copper_series_id,
            "copper_source": BCCH_COPPER_SOURCE_NAME,
            "global_usd_index": result.config.global_usd_index_id,
            "global_usd_source": GLOBAL_USD_SOURCE_NAME,
            "global_usd_weights": result.config.global_usd_weights_dict,
            "alignment": panel_metadata.get("alignment", {}),
        },
        "config": result.config.to_dict(),
        "embargo_counts": {str(k): v for k, v in result.embargo_counts.items()},
        "crossing_summary": result.crossing_summary,
        "total_historical_episodes": len(result.historical_episodes_df),
        "conditional_retrospective_note": CONDITIONAL_RETROSPECTIVE_NOTE,
    }


def _result_to_artifacts(
    result: ConditionalBacktestResult,
    manifest: dict[str, Any],
) -> ScenarioArtifacts:
    return ScenarioArtifacts(
        metrics_overall_df=result.metrics_overall_df,
        metrics_by_year_df=result.metrics_by_year_df,
        model_comparison_df=result.model_comparison_df,
        historical_episodes_df=result.historical_episodes_df,
        unconditional_latest_df=result.unconditional_latest_df,
        response_surface_grid_df=result.response_surface_grid_df,
        models_payload=result.fitted_models_payload,
        manifest=manifest,
    )


def save_scenario_artifacts(
    result: ConditionalBacktestResult,
    *,
    panel_metadata: dict[str, Any] | None = None,
    artifacts_dir: Path = DEFAULT_SCENARIOS_ARTIFACTS_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    generated_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Escribe atómicamente los Parquet, modelos JSON/texto y manifiesto de Etapa 6."""
    now_utc = (generated_at_utc or datetime.now(UTC)).astimezone(UTC)
    manifest = _build_manifest(
        result,
        panel_metadata=panel_metadata or {},
        timezone=timezone,
        generated_at_utc=now_utc,
    )

    frames: dict[str, pd.DataFrame] = {
        "metrics_overall": result.metrics_overall_df,
        "metrics_by_year": result.metrics_by_year_df,
        "model_comparison": result.model_comparison_df,
        "historical_episodes": result.historical_episodes_df,
        "unconditional_latest": result.unconditional_latest_df,
        "response_surface_grid": result.response_surface_grid_df,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for key, filename in SCENARIO_PARQUET_FILES.items():
        tmp_path = artifacts_dir / f".{filename}.tmp"
        final_path = artifacts_dir / filename
        frames[key].to_parquet(tmp_path, index=False)
        tmp_path.replace(final_path)

    tmp_models = artifacts_dir / f".{SCENARIO_MODELS_FILE}.tmp"
    final_models = artifacts_dir / SCENARIO_MODELS_FILE
    tmp_models.write_text(
        json.dumps(result.fitted_models_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_models.replace(final_models)

    tmp_manifest = artifacts_dir / f".{SCENARIO_MANIFEST_FILE}.tmp"
    final_manifest = artifacts_dir / SCENARIO_MANIFEST_FILE
    tmp_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_manifest.replace(final_manifest)
    return manifest


def _restore_dates(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in ("cutoff_date", "target_date"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col]).dt.date
    return out


def load_scenario_artifacts(
    artifacts_dir: Path = DEFAULT_SCENARIOS_ARTIFACTS_DIR,
) -> ScenarioArtifacts | None:
    """Carga los artefactos precalculados de Etapa 6 desde disco si están íntegros."""
    manifest_path = artifacts_dir / SCENARIO_MANIFEST_FILE
    models_path = artifacts_dir / SCENARIO_MODELS_FILE
    if not manifest_path.exists() or not models_path.exists():
        return None
    for filename in SCENARIO_PARQUET_FILES.values():
        if not (artifacts_dir / filename).exists():
            return None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        models_payload = json.loads(models_path.read_text(encoding="utf-8"))
        loaded = {
            key: _restore_dates(pd.read_parquet(artifacts_dir / filename))
            for key, filename in SCENARIO_PARQUET_FILES.items()
        }
    except (OSError, ValueError, json.JSONDecodeError):
        return None

    return ScenarioArtifacts(
        metrics_overall_df=loaded["metrics_overall"],
        metrics_by_year_df=loaded["metrics_by_year"],
        model_comparison_df=loaded["model_comparison"],
        historical_episodes_df=loaded["historical_episodes"],
        unconditional_latest_df=loaded["unconditional_latest"],
        response_surface_grid_df=loaded["response_surface_grid"],
        models_payload=models_payload,
        manifest=manifest,
    )


def get_scenarios_with_fallback(
    credentials: BCChCredentials | None = None,
    *,
    config: ScenariosConfig | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    artifacts_dir: Path = DEFAULT_SCENARIOS_ARTIFACTS_DIR,
    timezone: str = DEFAULT_TIMEZONE,
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR,
    force_recompute: bool = False,
    allow_live_retrain: bool = True,
    history_outcome: HistoryLoadOutcome | None = None,
) -> ScenariosLoadOutcome:
    """Sirve artefactos precalculados vigentes o ejecuta el pipeline completo de Etapa 6."""
    cfg = config or load_scenarios_config()
    cached = load_scenario_artifacts(artifacts_dir=artifacts_dir)

    if not force_recompute and not allow_live_retrain and cached is not None:
        cached_date = cached.manifest.get("latest_cutoff_date", "n/d")
        return ScenariosLoadOutcome(
            artifacts=cached,
            mode="precomputed",
            message=(
                f"Artefactos precalculados del laboratorio servidos al instante "
                f"(corte {cached_date}). Pulsa «Recalcular laboratorio» o ejecuta el CLI "
                "para actualizar con nuevos datos BCCh."
            ),
        )

    resolved_history = history_outcome or get_usd_clp_history_with_fallback(
        credentials=credentials,
        series_id=cfg.series_id,
        start_date=DEFAULT_HISTORY_START_DATE,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        timezone=timezone,
        cutoff_hour=cutoff_hour,
    )
    panel_outcome = get_exogenous_panel_with_fallback(
        resolved_history.df,
        credentials=credentials,
        copper_series_id=cfg.copper_series_id,
        global_usd_weights=cfg.global_usd_weights_dict,
        start_date=DEFAULT_HISTORY_START_DATE,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        timezone=timezone,
        cutoff_hour=cutoff_hour,
    )

    if panel_outcome.df is not None and not panel_outcome.df.empty:
        data_version = str(panel_outcome.metadata.get("version", "local_panel"))
        panel_max_date = str(
            pd.to_datetime(panel_outcome.df["observation_date"]).dt.date.max().isoformat()
        )

        if (
            not force_recompute
            and cached is not None
            and cached.manifest.get("latest_cutoff_date") == panel_max_date
            and cached.manifest.get("config") == cfg.to_dict()
        ):
            mode: Literal["precomputed", "cached_fallback"] = (
                "precomputed" if panel_outcome.mode == "live" else "cached_fallback"
            )
            msg = (
                "Artefactos precalculados del laboratorio vigentes servidos sin reentrenar."
                if mode == "precomputed"
                else (
                    "Artefactos precalculados alineados con el último panel local "
                    f"(desactualizado): {panel_outcome.message}"
                )
            )
            return ScenariosLoadOutcome(
                artifacts=cached,
                mode=mode,
                message=msg,
                error_detail=panel_outcome.error_detail,
            )

        result = run_conditional_scenario_backtest(
            panel_outcome.df,
            config=cfg,
            data_version=data_version,
        )
        now_utc = datetime.now(UTC)
        manifest = _build_manifest(
            result,
            panel_metadata=panel_outcome.metadata,
            timezone=timezone,
            generated_at_utc=now_utc,
        )
        with contextlib.suppress(OSError):
            manifest = save_scenario_artifacts(
                result,
                panel_metadata=panel_outcome.metadata,
                artifacts_dir=artifacts_dir,
                timezone=timezone,
                generated_at_utc=now_utc,
            )

        artifacts = _result_to_artifacts(result, manifest)
        run_mode: Literal["live", "cached_fallback"] = (
            "live" if panel_outcome.mode == "live" else "cached_fallback"
        )
        msg = (
            "Laboratorio de escenarios recalculado con USD/CLP, cobre BML y dólar global G6 BCCh."
            if run_mode == "live"
            else (
                "Laboratorio recalculado con el último panel local (desactualizado): "
                f"{panel_outcome.message}"
            )
        )
        return ScenariosLoadOutcome(
            artifacts=artifacts,
            mode=run_mode,
            message=msg,
            error_detail=panel_outcome.error_detail,
        )

    if cached is not None:
        return ScenariosLoadOutcome(
            artifacts=cached,
            mode="cached_fallback",
            message=(
                "No se pudo actualizar el panel exógeno BCCh. Se muestran los últimos artefactos "
                "precalculados del laboratorio (desactualizados)."
            ),
            error_detail=panel_outcome.error_detail or resolved_history.error_detail,
        )

    return ScenariosLoadOutcome(
        artifacts=None,
        mode="unavailable",
        message=(
            "No hay panel exógeno ni artefactos precalculados disponibles para Etapa 6. "
            "Ejecuta `uv run python scripts/run_scenarios.py` con credenciales BCCh configuradas."
        ),
        error_detail=panel_outcome.error_detail or resolved_history.error_detail,
    )
