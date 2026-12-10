"""Resolución segura de credenciales BCCh y configuración LLM desde st.secrets o entorno."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from radar_dolar.ingestion import BCChCredentials
from radar_dolar.news import LLMSettings

_BCCH_KEYS = ("BCCH_TOKEN", "BCCH_USER", "BCCH_PASSWORD")
_LLM_KEYS = (
    "LLM_BACKEND",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "LLM_API_KEY",
    "OPENAI_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
)


def _merge_env_and_secrets(keys: tuple[str, ...]) -> dict[str, str]:
    load_dotenv()
    merged: dict[str, str] = {
        key: value for key in keys if (value := os.getenv(key)) and value.strip()
    }
    try:
        for key in keys:
            if key in st.secrets and st.secrets[key]:
                merged[key] = str(st.secrets[key])
    except Exception:
        pass
    return merged


def resolve_bcch_credentials() -> BCChCredentials:
    """Lee credenciales BCCh desde st.secrets (prioridad) o variables de entorno."""
    return BCChCredentials.from_mapping(_merge_env_and_secrets(_BCCH_KEYS))


def resolve_llm_settings() -> LLMSettings:
    """Lee configuración opcional de extractor LLM desde st.secrets (prioridad) o entorno."""
    return LLMSettings.from_mapping(_merge_env_and_secrets(_LLM_KEYS))
