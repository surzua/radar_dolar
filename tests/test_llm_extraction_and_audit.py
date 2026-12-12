"""Pruebas de extracción estructurada, licencias, auditoría y ledger prospectivo (Etapa 5)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

from radar_dolar.news import (
    GeminiAPIExtractor,
    HumanAuditAnnotation,
    LLMSettings,
    LocalRuleBaselineExtractor,
    OpenAICompatibleLLMExtractor,
    compute_cohens_kappa,
    compute_extraction_audit_metrics,
    evaluate_prospective_ledger,
    events_to_dataframe,
    extractions_to_dataframe,
    freeze_prospective_extractions,
    load_curated_events,
    load_frozen_event_ids,
    load_human_audit_annotations,
    load_prompt_template,
    load_prospective_ledger,
    run_extraction_batch,
)


def _sample_events_df() -> pd.DataFrame:
    curated, invalid = load_curated_events(Path("data/events/curated_events.jsonl"))
    assert invalid == 0
    return events_to_dataframe(curated)


def test_local_baseline_extractor_and_human_audit_concordance() -> None:
    events_df = _sample_events_df()
    prompt_text, prompt_sha = load_prompt_template(Path("configs/prompts/extraction_v1.md"))
    extractor = LocalRuleBaselineExtractor()

    batch = run_extraction_batch(
        events_df,
        extractor=extractor,
        prompt_text=prompt_text,
        prompt_version="extraction_v1",
        prompt_sha256=prompt_sha,
    )
    assert batch.succeeded == len(events_df)
    assert batch.failed == 0
    assert batch.total_cost_usd == 0.0

    ext_df = extractions_to_dataframe(batch.records)
    annotations = load_human_audit_annotations(Path("data/events/audit_sample_v1.jsonl"))
    assert len(annotations) == 24

    audit = compute_extraction_audit_metrics(ext_df, annotations)
    assert audit.n_audited == 24
    assert 0.0 <= audit.topic_agreement_pct <= 100.0
    assert 0.0 <= audit.direction_agreement_pct <= 100.0
    assert audit.ambiguous_cases_count >= 1
    assert not audit.confidence_calibration_df.empty


def test_third_party_license_gate_blocks_unauthorized_sources() -> None:
    events_df = _sample_events_df().head(6)
    prompt_text, prompt_sha = load_prompt_template(Path("configs/prompts/extraction_v1.md"))

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "topic": "politica_monetaria_fed",
                                    "entities": ["FOMC", "Federal Reserve"],
                                    "direction_hypothesis": "ambiguous",
                                    "horizon": "short_5d",
                                    "evidence_span": "Committee decided to maintain target range.",
                                    "confidence": 0.65,
                                }
                            )
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 45},
    }
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = mock_resp

    gemini = GeminiAPIExtractor(
        api_key="test-key",
        cost_per_1m_input_usd=0.10,
        cost_per_1m_output_usd=0.40,
        session=mock_session,
    )
    # Autorizar SOLO fed_fomc_curated -> cualquier otra fuente debe bloquearse por licencia
    batch = run_extraction_batch(
        events_df,
        extractor=gemini,
        prompt_text=prompt_text,
        prompt_version="extraction_v1",
        prompt_sha256=prompt_sha,
        allowed_third_party_sources=("fed_fomc_curated",),
    )

    n_allowed = int((events_df["source_id"] == "fed_fomc_curated").sum())
    n_blocked = len(events_df) - n_allowed
    assert batch.succeeded == n_allowed
    assert batch.skipped_license == n_blocked
    assert batch.total_input_tokens == n_allowed * 120
    assert batch.total_cost_usd > 0.0


def test_openai_compatible_local_ollama_does_not_trigger_third_party_block() -> None:
    events_df = _sample_events_df().head(2)
    prompt_text, prompt_sha = load_prompt_template(Path("configs/prompts/extraction_v1.md"))

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "topic": "politica_monetaria_fed",
                            "entities": ["FOMC"],
                            "direction_hypothesis": "upward_usd",
                            "horizon": "short_5d",
                            "evidence_span": "Raise target range",
                            "confidence": 0.7,
                        }
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 90, "completion_tokens": 35},
    }
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = mock_resp

    local_llm = OpenAICompatibleLLMExtractor(
        base_url="http://localhost:11434/v1",
        model_version="qwen2.5:7b",
        session=mock_session,
    )
    assert local_llm.sends_to_third_party is False

    batch = run_extraction_batch(
        events_df,
        extractor=local_llm,
        prompt_text=prompt_text,
        prompt_version="extraction_v1",
        prompt_sha256=prompt_sha,
        allowed_third_party_sources=(),
    )
    assert batch.succeeded == 2
    assert batch.skipped_license == 0


def test_prospective_ledger_is_append_only_and_evaluates_matured_vs_pending(tmp_path: Path) -> None:
    events_df = _sample_events_df().head(3)
    prompt_text, prompt_sha = load_prompt_template(Path("configs/prompts/extraction_v1.md"))
    batch = run_extraction_batch(
        events_df,
        extractor=LocalRuleBaselineExtractor(),
        prompt_text=prompt_text,
        prompt_version="extraction_v1",
        prompt_sha256=prompt_sha,
    )

    ledger_path = tmp_path / "frozen.jsonl"
    n1, tot1 = freeze_prospective_extractions(
        batch.records,
        cutoff_date=date(2026, 11, 20),
        ledger_path=ledger_path,
        frozen_at_utc=datetime(2026, 11, 20, 21, 0, tzinfo=UTC),
    )
    assert n1 == 3
    assert tot1 == 3

    # Re-congelar los mismos registros NO debe duplicar entradas
    n2, tot2 = freeze_prospective_extractions(
        batch.records,
        cutoff_date=date(2026, 11, 21),
        ledger_path=ledger_path,
    )
    assert n2 == 0
    assert tot2 == 3

    entries = load_prospective_ledger(ledger_path)
    dates = pd.bdate_range("2026-11-18", periods=10).date
    series_df = pd.DataFrame(
        {"observation_date": dates, "value": [950.0 + i * 2.0 for i in range(10)]}
    )
    eval_df = evaluate_prospective_ledger(entries, series_df, horizon_obs=5)
    assert len(eval_df) == 3
    assert (eval_df["status"] == "madurado_prospectivo").all()


def test_cohens_kappa_and_annotation_validation() -> None:
    assert compute_cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    assert compute_cohens_kappa(["a", "a", "b", "b"], ["b", "b", "a", "a"]) < 0.0
    ann = HumanAuditAnnotation(
        event_id="evt_test1",
        human_topic="politica_monetaria_fed",
        human_direction_hypothesis="ambiguous",
    )
    assert ann.date_extraction_ok is True


def test_llm_settings_resolution_order_and_secret_masking() -> None:
    # 1. Sin claves -> fallback determinista local sin costo
    s_default = LLMSettings.from_mapping({})
    assert s_default.backend == "local_rule"
    assert s_default.uses_third_party is False
    assert isinstance(s_default.build_extractor(), LocalRuleBaselineExtractor)

    # 2. GEMINI_API_KEY presente -> autodetección Gemini y sin exponer clave en repr
    s_gemini = LLMSettings.from_mapping(
        {"GEMINI_API_KEY": "super-secret-key", "GEMINI_MODEL": "gemini-3.5-flash-lite"}
    )
    assert s_gemini.backend == "gemini"
    assert s_gemini.uses_third_party is True
    assert "super-secret-key" not in repr(s_gemini)
    assert isinstance(s_gemini.build_extractor(), GeminiAPIExtractor)

    # 3. Ollama local vía LLM_BASE_URL -> openai_compatible sin terceros
    s_ollama = LLMSettings.from_mapping(
        {"LLM_BASE_URL": "http://localhost:11434/v1", "LLM_MODEL": "qwen2.5:7b"}
    )
    assert s_ollama.backend == "openai_compatible"
    assert s_ollama.uses_third_party is False
    assert isinstance(s_ollama.build_extractor(), OpenAICompatibleLLMExtractor)

    # 4. Override explícito a local_rule aun con clave presente
    s_forced = LLMSettings.from_mapping(
        {"LLM_BACKEND": "local_rule", "GEMINI_API_KEY": "super-secret-key"}
    )
    assert s_forced.backend == "local_rule"


def test_incremental_extraction_cache_and_skip_ids_avoid_duplicate_api_calls(
    tmp_path: Path,
) -> None:
    events_df = _sample_events_df()
    fed_events = events_df.loc[events_df["source_id"] == "fed_fomc_curated"].head(3).copy()
    assert len(fed_events) == 3
    prompt_text, prompt_sha = load_prompt_template(Path("configs/prompts/extraction_v1.md"))

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "topic": "politica_monetaria_fed",
                                    "entities": ["FOMC"],
                                    "direction_hypothesis": "ambiguous",
                                    "horizon": "short_5d",
                                    "evidence_span": "Maintain target range.",
                                    "confidence": 0.6,
                                }
                            )
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 30},
    }
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = mock_resp

    gemini = GeminiAPIExtractor(api_key="test-key", session=mock_session)

    # Primera corrida: extrae los 2 primeros eventos y los congela en ledger
    batch1 = run_extraction_batch(
        fed_events.head(2),
        extractor=gemini,
        prompt_text=prompt_text,
        prompt_version="extraction_v1",
        prompt_sha256=prompt_sha,
        allowed_third_party_sources=("fed_fomc_curated",),
    )
    assert mock_session.post.call_count == 2
    assert batch1.succeeded == 2

    ledger_path = tmp_path / "frozen_extractions.jsonl"
    freeze_prospective_extractions(
        batch1.records,
        cutoff_date=date(2026, 12, 10),
        ledger_path=ledger_path,
    )
    frozen_ids = load_frozen_event_ids(
        ledger_path,
        model_version=gemini.model_version,
        prompt_version="extraction_v1",
        prompt_sha256=prompt_sha,
    )
    assert len(frozen_ids) == 2

    # Segunda corrida con skip_event_ids: solo debe llamar a la API para el 3.er evento nuevo
    mock_session.post.reset_mock()
    batch2 = run_extraction_batch(
        fed_events,
        extractor=gemini,
        prompt_text=prompt_text,
        prompt_version="extraction_v1",
        prompt_sha256=prompt_sha,
        allowed_third_party_sources=("fed_fomc_curated",),
        skip_event_ids=frozen_ids,
    )
    assert mock_session.post.call_count == 1
    assert batch2.succeeded == 1

    # Tercera corrida con cached_extractions: reutiliza los 2 previos y llama solo 1 vez
    mock_session.post.reset_mock()
    cached_map = {rec.event_id: rec for rec in batch1.records}
    batch3 = run_extraction_batch(
        fed_events,
        extractor=gemini,
        prompt_text=prompt_text,
        prompt_version="extraction_v1",
        prompt_sha256=prompt_sha,
        allowed_third_party_sources=("fed_fomc_curated",),
        cached_extractions=cached_map,
    )
    assert mock_session.post.call_count == 1
    assert batch3.succeeded == 3
    assert batch3.reused_cached == 2
