"""Pruebas unitarias del registro prospectivo inmutable de pronósticos (Etapa 7)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from radar_dolar.ops import (
    evaluate_forecast_ledger,
    freeze_latest_forecasts,
    load_forecast_ledger,
    load_forecast_ledger_eval,
    save_forecast_ledger_eval,
    summarize_forecast_ledger,
    verify_forecast_ledger_integrity,
)


def _sample_latest_forecasts(cutoff: date = date(2026, 12, 1)) -> pd.DataFrame:
    ref = 1000.0
    rows = []
    for horizon in (1, 5):
        rows.append(
            {
                "forecast_id": "forecast_v1",
                "series_id": "F073.TCO.PRE.Z.D",
                "data_version": "v_test",
                "model_id": "naive_zero_return",
                "model_name": "Nivel sin cambio (RW)",
                "model_version": "rw_v1",
                "horizon_obs": horizon,
                "cutoff_date": cutoff,
                "reference_price_clp": ref,
                "pred_return_q10": -0.01 * horizon,
                "pred_return_q50": 0.0,
                "pred_return_q90": 0.01 * horizon,
                "pred_price_q10": ref * np.exp(-0.01 * horizon),
                "pred_price_q50": ref,
                "pred_price_q90": ref * np.exp(0.01 * horizon),
                "dist_family": None,
            }
        )
        rows.append(
            {
                "forecast_id": "forecast_v1",
                "series_id": "F073.TCO.PRE.Z.D",
                "data_version": "v_test",
                "model_id": "garch_t_volatility",
                "model_name": "GARCH(1,1)-t",
                "model_version": "garch_v1",
                "horizon_obs": horizon,
                "cutoff_date": cutoff,
                "reference_price_clp": ref,
                "pred_return_q10": -0.008 * horizon,
                "pred_return_q50": 0.002,
                "pred_return_q90": 0.012 * horizon,
                "pred_price_q10": ref * np.exp(-0.008 * horizon),
                "pred_price_q50": ref * np.exp(0.002),
                "pred_price_q90": ref * np.exp(0.012 * horizon),
                "dist_family": "student_t",
            }
        )
    return pd.DataFrame(rows)


def test_freeze_latest_forecasts_is_append_only_and_verifies_sha256(tmp_path: Path) -> None:
    ledger_path = tmp_path / "forecast_ledger.jsonl"
    df_day1 = _sample_latest_forecasts(date(2026, 12, 1))

    new_1, total_1 = freeze_latest_forecasts(
        df_day1,
        ledger_path=ledger_path,
        frozen_at_utc=datetime(2026, 12, 1, 22, 0, tzinfo=UTC),
    )
    assert new_1 == 4
    assert total_1 == 4

    # Re-ejecutar con la misma fecha/modelo no duplica ni reescribe
    modified_same_key = df_day1.copy()
    modified_same_key["pred_price_q50"] = 9999.0
    new_dup, total_dup = freeze_latest_forecasts(
        modified_same_key,
        ledger_path=ledger_path,
        frozen_at_utc=datetime(2026, 12, 1, 23, 0, tzinfo=UTC),
    )
    assert new_dup == 0
    assert total_dup == 4

    entries = load_forecast_ledger(ledger_path)
    assert all(e.pred_price_q50 < 2000.0 for e in entries)
    integrity = verify_forecast_ledger_integrity(entries)
    assert integrity["is_intact"] is True
    assert integrity["valid_hashes"] == 4
    assert integrity["invalid_hashes"] == 0

    # Si alguien adultera una línea del JSONL, el auditor detecta hash inválido
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["pred_price_q50"] = 1234.56
    lines[0] = json.dumps(tampered)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tampered_entries = load_forecast_ledger(ledger_path)
    tampered_audit = verify_forecast_ledger_integrity(tampered_entries)
    assert tampered_audit["is_intact"] is False
    assert tampered_audit["invalid_hashes"] == 1


def test_evaluate_and_summarize_forecast_ledger_tracks_maturation(tmp_path: Path) -> None:
    ledger_path = tmp_path / "forecast_ledger.jsonl"
    eval_path = tmp_path / "forecast_ledger_eval.parquet"
    df_day1 = _sample_latest_forecasts(date(2026, 12, 1))
    freeze_latest_forecasts(df_day1, ledger_path=ledger_path)
    entries = load_forecast_ledger(ledger_path)

    # Serie con solo 3 observaciones posteriores al 2026-12-01:
    # h=1 debe madurar, h=5 debe seguir pendiente_maduracion.
    series_df = pd.DataFrame(
        {
            "observation_date": [
                date(2026, 12, 1),
                date(2026, 12, 2),
                date(2026, 12, 3),
                date(2026, 12, 4),
            ],
            "value": [1000.0, 1005.0, 1010.0, 1008.0],
        }
    )

    eval_df = evaluate_forecast_ledger(entries, series_df)
    assert len(eval_df) == 4

    h1 = eval_df.loc[eval_df["horizon_obs"] == 1]
    h5 = eval_df.loc[eval_df["horizon_obs"] == 5]
    assert (h1["status"] == "madurado_prospectivo").all()
    assert (h5["status"] == "pendiente_maduracion").all()
    assert h1["actual_price_clp"].eq(1005.0).all()
    assert h1["covered_80"].all()
    assert h1["hash_valid"].all()

    summary = summarize_forecast_ledger(eval_df)
    assert len(summary) == 4
    h1_sum = summary.loc[summary["horizon_obs"] == 1]
    assert (h1_sum["n_matured"] == 1).all()
    assert (h1_sum["n_pending"] == 0).all()
    garch_h1 = h1_sum.loc[h1_sum["model_id"] == "garch_t_volatility"].iloc[0]
    assert pd.notna(garch_h1["pinball_gain_vs_bench_pct"])

    save_forecast_ledger_eval(eval_df, eval_path)
    reloaded = load_forecast_ledger_eval(eval_path)
    assert len(reloaded) == 4
    assert set(reloaded["status"].unique()) == {"madurado_prospectivo", "pendiente_maduracion"}
