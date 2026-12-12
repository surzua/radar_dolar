"""Pruebas de persistencia de artefactos y fallback del pipeline del torneo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from radar_dolar.evaluation import TournamentConfig, run_benchmark_backtest
from radar_dolar.ingestion import BCChCredentials
from radar_dolar.pipelines import (
    HistoryLoadOutcome,
    get_tournament_with_fallback,
    load_tournament_artifacts,
    save_tournament_artifacts,
)


def _sample_series(n_days: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2024-08-01", periods=n_days).date
    prices = 950.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n_days)))
    return pd.DataFrame(
        {
            "series_id": "F073.TCO.PRE.Z.D",
            "observation_date": dates,
            "value": prices,
            "unit": "CLP/USD",
            "source": "BCCh",
            "version": "v_test",
        }
    )


def test_save_and_load_tournament_artifacts_roundtrip(tmp_path: Path) -> None:
    df = _sample_series()
    cfg = TournamentConfig(
        horizons_obs=(1, 5),
        rolling_window_obs=25,
        min_warmup_obs=25,
        development_end_date=df["observation_date"].iloc[80],
    )
    result = run_benchmark_backtest(df, config=cfg, data_version="v_test")
    manifest = save_tournament_artifacts(result, artifacts_dir=tmp_path)

    assert manifest["tournament_id"] == "tournament_v1"
    assert manifest["data_version"] == "v_test"

    loaded = load_tournament_artifacts(artifacts_dir=tmp_path)
    assert loaded is not None
    preds, overall, by_year, loaded_manifest = loaded
    assert len(preds) == len(result.predictions_df)
    assert len(overall) == len(result.metrics_overall_df)
    assert len(by_year) == len(result.metrics_by_year_df)
    assert loaded_manifest["embargo_counts"] == {"1": 1, "5": 5}


def test_tournament_fallback_uses_saved_artifacts_when_no_data_available(tmp_path: Path) -> None:
    df = _sample_series()
    cfg = TournamentConfig(
        horizons_obs=(1, 5),
        rolling_window_obs=25,
        min_warmup_obs=25,
        development_end_date=df["observation_date"].iloc[80],
    )
    result = run_benchmark_backtest(df, config=cfg, data_version="v_test")
    artifacts_dir = tmp_path / "artifacts"
    save_tournament_artifacts(result, artifacts_dir=artifacts_dir)

    outcome = get_tournament_with_fallback(
        credentials=BCChCredentials(),
        config=cfg,
        raw_dir=tmp_path / "empty_raw",
        processed_dir=tmp_path / "empty_processed",
        artifacts_dir=artifacts_dir,
    )
    assert outcome.mode == "cached_fallback"
    assert outcome.metrics_overall_df is not None
    assert not outcome.metrics_overall_df.empty


def test_tournament_reuses_precomputed_artifacts_when_date_unchanged(tmp_path: Path) -> None:
    df = _sample_series()
    cfg = TournamentConfig(
        horizons_obs=(1, 5),
        rolling_window_obs=25,
        min_warmup_obs=25,
        development_end_date=df["observation_date"].iloc[80],
    )
    result = run_benchmark_backtest(df, config=cfg, data_version="v_test")
    artifacts_dir = tmp_path / "artifacts"
    manifest = save_tournament_artifacts(result, artifacts_dir=artifacts_dir)
    assert manifest["latest_cutoff_date"] == df["observation_date"].iloc[-1].isoformat()

    preds_path = artifacts_dir / "predictions.parquet"
    mtime_before = preds_path.stat().st_mtime_ns

    prefetched = HistoryLoadOutcome(
        df=df,
        metadata={"version": "v_same_day"},
        mode="live",
        message="ok",
    )
    outcome = get_tournament_with_fallback(
        config=cfg,
        artifacts_dir=artifacts_dir,
        history_outcome=prefetched,
    )
    assert outcome.mode == "precomputed"
    assert outcome.manifest["data_version"] == "v_test"
    assert preds_path.stat().st_mtime_ns == mtime_before
