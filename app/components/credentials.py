"""Resolución segura de credenciales BCCh desde st.secrets o entorno."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from radar_dolar.ingestion import BCChCredentials


def resolve_bcch_credentials() -> BCChCredentials:
    """Lee credenciales BCCh desde st.secrets (prioridad) o variables de entorno."""
    load_dotenv()
    merged: dict[str, str] = {
        key: value
        for key in ("BCCH_TOKEN", "BCCH_USER", "BCCH_PASSWORD")
        if (value := os.getenv(key))
    }
    try:
        for key in ("BCCH_TOKEN", "BCCH_USER", "BCCH_PASSWORD"):
            if key in st.secrets and st.secrets[key]:
                merged[key] = str(st.secrets[key])
    except Exception:
        pass
    return BCChCredentials.from_mapping(merged)
