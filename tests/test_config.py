"""Pruebas de configuración base."""

from __future__ import annotations

import pytest

from radar_dolar.config import (
    BCCH_USD_OBSERVADO_SERIES_ID,
    DEFAULT_SETTINGS,
    Settings,
)


def test_default_settings_match_roadmap() -> None:
    assert DEFAULT_SETTINGS.series_id == BCCH_USD_OBSERVADO_SERIES_ID == "F073.TCO.PRE.Z.D"
    assert DEFAULT_SETTINGS.timezone == "America/Santiago"
    assert DEFAULT_SETTINGS.horizons_obs == (1, 5, 20)
    assert DEFAULT_SETTINGS.default_scenario_rates_clp == (1000.0, 1025.0, 1050.0)
    assert str(DEFAULT_SETTINGS.tzinfo) == "America/Santiago"


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RADAR_TIMEZONE", "UTC")
    monkeypatch.setenv("RADAR_CUTOFF_HOUR", "16")

    settings = Settings.from_env()
    assert settings.timezone == "UTC"
    assert settings.cutoff_hour == 16


def test_settings_rejects_invalid_cutoff_hour() -> None:
    with pytest.raises(ValueError, match="cutoff_hour"):
        Settings(cutoff_hour=25)
