"""Configuración operativa y de gobernanza para la Etapa 7."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, model_validator

from radar_dolar.config import DEFAULT_CUTOFF_HOUR, DEFAULT_TIMEZONE

DEFAULT_OPS_CONFIG_PATH = Path("configs/ops_v1.toml")
DEFAULT_OPS_ARTIFACTS_DIR = Path("artifacts/ops")


class ImpactCycleTargets(BaseModel):
    """Metas orientativas del ciclo comunitario (Sección 11 del roadmap)."""

    model_config = ConfigDict(frozen=True)

    cycle_name: str = "Ciclo 1 (lanzamiento comunitario)"
    interviews_target: int = Field(default=5, ge=1)
    simulator_testers_target: int = Field(default=10, ge=1)
    technical_contributions_target: int = Field(default=3, ge=1)


class OpsConfig(BaseModel):
    """Parámetros congelados de frescura, operación y gobernanza."""

    model_config = ConfigDict(frozen=True)

    ops_id: str = "ops_v1"
    timezone: str = DEFAULT_TIMEZONE
    cutoff_hour: int = Field(default=DEFAULT_CUTOFF_HOUR, ge=0, le=23)

    warning_age_business_days: int = Field(default=2, ge=0)
    max_forecast_age_business_days: int = Field(default=5, ge=1)
    max_secondary_artifact_age_business_days: int = Field(default=15, ge=1)

    repository_url: str = "https://github.com/surzua/radar_dolar"
    app_url: str = "https://radar-dolar.streamlit.app/"
    maintainer_name: str = "Sebastián Urzúa"
    maintainer_handle: str = "@surzua"
    scheduled_cadence: str = (
        "Lunes a viernes post-corte (22:30 UTC · ~18:30–19:30 America/Santiago) "
        "vía GitHub Actions; LLM ablation bajo demanda."
    )
    monthly_review_schedule: str = (
        "Primer viernes hábil de cada mes (revisión de calibración prospectiva, "
        "fuentes, licencias e issues)."
    )
    alert_channel: str = (
        "GitHub Issues con etiqueta `ops-alert`, Telegram "
        "(`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`) y webhook opcional (`OPS_ALERT_WEBHOOK_URL`)."
    )

    ops_artifacts_dir: str = "artifacts/ops"
    forecast_ledger_path: str = "artifacts/ops/forecast_ledger.jsonl"
    forecast_ledger_eval_path: str = "artifacts/ops/forecast_ledger_eval.parquet"
    run_history_path: str = "artifacts/ops/run_history.jsonl"
    data_corrections_path: str = "artifacts/ops/data_corrections.jsonl"
    community_impact_path: str = "artifacts/ops/community_impact.json"
    health_status_path: str = "artifacts/ops/health_status.json"

    impact_cycle_targets: ImpactCycleTargets = Field(default_factory=ImpactCycleTargets)

    @model_validator(mode="after")
    def _validate_policy(self) -> OpsConfig:
        ZoneInfo(self.timezone)
        if self.warning_age_business_days > self.max_forecast_age_business_days:
            msg = (
                "warning_age_business_days no puede superar max_forecast_age_business_days "
                f"({self.warning_age_business_days} > {self.max_forecast_age_business_days})."
            )
            raise ValueError(msg)
        return self

    def to_dict(self) -> dict[str, Any]:
        """Serializa la configuración a un diccionario estándar."""
        return self.model_dump(mode="json")


def load_ops_config(config_path: Path = DEFAULT_OPS_CONFIG_PATH) -> OpsConfig:
    """Carga ``configs/ops_v1.toml`` si existe, o retorna valores por defecto."""
    if not config_path.exists():
        return OpsConfig()
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    return OpsConfig(**raw)
