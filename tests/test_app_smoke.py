"""Smoke tests deterministas de las páginas Streamlit (Etapas 0 y 1)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from radar_dolar.ingestion import FetchOutcome
from radar_dolar.pipelines import HistoryLoadOutcome

ROOT_DIR = Path(__file__).resolve().parents[1]
HOME_PATH = ROOT_DIR / "app" / "Home.py"
HISTORIA_PATH = ROOT_DIR / "app" / "pages" / "1_Historia.py"


def test_home_app_renders_cleanly_in_manual_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "radar_dolar.ingestion.get_latest_usd_clp_with_fallback",
        lambda **_: FetchOutcome(
            observation=None,
            mode="manual_only",
            message="Modo manual para prueba determinista.",
        ),
    )

    at = AppTest.from_file(str(HOME_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Radar de shocks USD/CLP" in at.title[0].value

    markdown_text = "\n".join(block.value for block in at.markdown)
    assert "F073.TCO.PRE.Z.D" in markdown_text
    lower_text = markdown_text.lower()
    assert "no pronósticos" in lower_text or "no son pronósticos" in lower_text
    assert len(at.dataframe) >= 1


def test_home_app_recomputes_when_amount_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "radar_dolar.ingestion.get_latest_usd_clp_with_fallback",
        lambda **_: FetchOutcome(
            observation=None,
            mode="manual_only",
            message="Modo manual para prueba determinista.",
        ),
    )

    at = AppTest.from_file(str(HOME_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    at.number_input[0].set_value(2000.0).run()

    assert not at.exception
    metric_values = [metric.value for metric in at.metric]
    assert "USD 2.000,00" in metric_values


def test_historia_page_renders_metrics_episodes_and_export(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_df = pd.DataFrame(
        [
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 1),
                "value": 980.0,
                "unit": "CLP/USD",
                "source": "Banco Central de Chile (BCCh) — Dólar observado",
                "available_at": "2026-12-01T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v20261208T210000Z",
            },
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 4),
                "value": 1030.0,
                "unit": "CLP/USD",
                "source": "Banco Central de Chile (BCCh) — Dólar observado",
                "available_at": "2026-12-04T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v20261208T210000Z",
            },
            {
                "series_id": "F073.TCO.PRE.Z.D",
                "observation_date": date(2026, 12, 7),
                "value": 1035.9,
                "unit": "CLP/USD",
                "source": "Banco Central de Chile (BCCh) — Dólar observado",
                "available_at": "2026-12-07T21:00:00+00:00",
                "retrieved_at": "2026-12-08T21:00:00+00:00",
                "version": "v20261208T210000Z",
            },
        ]
    )
    sample_meta = {
        "series_id": "F073.TCO.PRE.Z.D",
        "min_date": "2026-12-01",
        "max_date": "2026-12-07",
        "total_observations": 3,
        "retrieved_at_santiago": "2026-12-08T20:57:00-03:00",
        "version": "v20261208T210000Z",
        "validation": {"valid_rows": 3, "quarantined_rows": 0, "duplicate_dates_removed": 0},
    }
    monkeypatch.setattr(
        "radar_dolar.pipelines.get_usd_clp_history_with_fallback",
        lambda **_: HistoryLoadOutcome(
            df=sample_df,
            metadata=sample_meta,
            mode="live",
            message="Serie de prueba determinista.",
        ),
    )

    at = AppTest.from_file(str(HISTORIA_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Radar histórico USD/CLP" in at.title[0].value
    assert len(at.metric) >= 4
    assert len(at.dataframe) >= 2
