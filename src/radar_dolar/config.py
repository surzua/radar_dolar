"""Configuración base del proyecto Radar de shocks USD/CLP."""

from __future__ import annotations

import os
from dataclasses import dataclass
from zoneinfo import ZoneInfo

BCCH_USD_OBSERVADO_SERIES_ID = "F073.TCO.PRE.Z.D"
DEFAULT_TIMEZONE = "America/Santiago"
DEFAULT_CUTOFF_HOUR = 18
DEFAULT_HORIZONS_OBS: tuple[int, ...] = (1, 5, 20)
DEFAULT_SCENARIO_RATES_CLP: tuple[float, ...] = (1000.0, 1025.0, 1050.0)


@dataclass(frozen=True)
class Settings:
    """Parámetros de configuración no sensibles y acceso a credenciales por entorno."""

    series_id: str = BCCH_USD_OBSERVADO_SERIES_ID
    timezone: str = DEFAULT_TIMEZONE
    cutoff_hour: int = DEFAULT_CUTOFF_HOUR
    horizons_obs: tuple[int, ...] = DEFAULT_HORIZONS_OBS
    default_scenario_rates_clp: tuple[float, ...] = DEFAULT_SCENARIO_RATES_CLP

    def __post_init__(self) -> None:
        ZoneInfo(self.timezone)
        if not 0 <= self.cutoff_hour <= 23:
            msg = f"cutoff_hour debe estar entre 0 y 23, recibido: {self.cutoff_hour}"
            raise ValueError(msg)

    @property
    def tzinfo(self) -> ZoneInfo:
        """Retorna el objeto ZoneInfo configurado."""
        return ZoneInfo(self.timezone)

    @classmethod
    def from_env(cls) -> Settings:
        """Construye Settings leyendo variables de entorno opcionales."""
        timezone = os.getenv("RADAR_TIMEZONE", DEFAULT_TIMEZONE)
        cutoff_raw = os.getenv("RADAR_CUTOFF_HOUR", str(DEFAULT_CUTOFF_HOUR))
        return cls(timezone=timezone, cutoff_hour=int(cutoff_raw))


DEFAULT_SETTINGS = Settings()
