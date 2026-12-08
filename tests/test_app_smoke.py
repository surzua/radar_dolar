"""Smoke tests de la aplicación Streamlit de Etapa 0."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "Home.py"


def test_home_app_renders_cleanly_in_manual_mode() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Radar de shocks USD/CLP" in at.title[0].value

    markdown_text = "\n".join(block.value for block in at.markdown)
    assert "F073.TCO.PRE.Z.D" in markdown_text
    lower_text = markdown_text.lower()
    assert "no pronósticos" in lower_text or "no son pronósticos" in lower_text
    assert len(at.dataframe) >= 1


def test_home_app_recomputes_when_amount_changes() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    at.number_input[0].set_value(2000.0).run()

    assert not at.exception
    metric_values = [metric.value for metric in at.metric]
    assert "USD 2.000,00" in metric_values
