"""Auditoría humana estratificada, concordancia y chequeo de confianza verbal (Etapa 5).

Mide:
- Concordancia exacta y Cohen's kappa en ``topic`` y ``direction_hypothesis``.
- Exactitud en la extracción/normalización de fechas.
- Casos ambiguos revisados.
- Calibración real de la confianza verbal (``confidence``) frente al acierto humano,
  evitando asumir que el número reportado por el extractor esté calibrado.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from radar_dolar.news.extraction import DirectionHypothesis, ExtractionTopic


class HumanAuditAnnotation(BaseModel):
    """Anotación manual de referencia para evaluar concordancia del extractor."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(min_length=4)
    source_id: str = Field(default="")
    category: str = Field(default="")
    human_topic: ExtractionTopic
    human_direction_hypothesis: DirectionHypothesis
    date_extraction_ok: bool = True
    is_ambiguous_case: bool = False
    reviewer_note: str = Field(default="", max_length=280)


@dataclass(frozen=True)
class AuditSummary:
    """Resumen de métricas de concordancia humana y calibración verbal."""

    n_audited: int
    topic_agreement_pct: float
    topic_cohens_kappa: float
    direction_agreement_pct: float
    direction_cohens_kappa: float
    date_accuracy_pct: float
    ambiguous_cases_count: int
    confidence_calibration_df: pd.DataFrame
    audit_detail_df: pd.DataFrame


def compute_cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Calcula el coeficiente kappa de Cohen entre dos etiquetadores."""
    if not labels_a or len(labels_a) != len(labels_b):
        return float("nan")
    n = len(labels_a)
    po = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    categories = sorted(set(labels_a) | set(labels_b))
    pe = sum((labels_a.count(cat) / n) * (labels_b.count(cat) / n) for cat in categories)
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
    return float((po - pe) / (1.0 - pe))


def build_stratified_audit_sample(
    events_df: pd.DataFrame,
    *,
    sample_size: int = 24,
    seed: int = 42,
) -> pd.DataFrame:
    """Construye una muestra estratificada por fuente y categoría para revisión manual."""
    if events_df.empty:
        return events_df.copy()

    rng = np.random.default_rng(seed)
    work = events_df.copy()
    work["_stratum"] = work["source_id"].astype(str) + "|" + work["category"].astype(str)
    strata = sorted(work["_stratum"].unique().tolist())

    selected_indices: list[int] = []
    # 1. Garantizar al menos 1 ejemplo por estrato
    for st_key in strata:
        group_idx = work.index[work["_stratum"] == st_key].to_numpy()
        chosen = int(rng.choice(group_idx))
        selected_indices.append(chosen)

    # 2. Completar hasta sample_size de manera proporcional a los estratos restantes
    remaining = max(0, min(sample_size, len(work)) - len(selected_indices))
    if remaining > 0:
        pool = work.index[~work.index.isin(selected_indices)].to_numpy()
        if pool.size > 0:
            extra = rng.choice(pool, size=min(remaining, pool.size), replace=False).tolist()
            selected_indices.extend(int(i) for i in extra)

    sample = work.loc[selected_indices].drop(columns=["_stratum"]).copy()
    return sample.sort_values("published_date", ascending=False).reset_index(drop=True)


def load_human_audit_annotations(path: Path) -> list[HumanAuditAnnotation]:
    """Carga anotaciones humanas de auditoría desde JSONL."""
    if not path.exists():
        return []
    annotations: list[HumanAuditAnnotation] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            annotations.append(HumanAuditAnnotation(**json.loads(raw)))
        except (ValidationError, json.JSONDecodeError, ValueError):
            continue
    return annotations


def compute_extraction_audit_metrics(
    extractions_df: pd.DataFrame,
    annotations: list[HumanAuditAnnotation],
) -> AuditSummary:
    """Compara extracciones automáticas contra anotaciones manuales estratificadas."""
    empty_df = pd.DataFrame()
    if extractions_df.empty or not annotations:
        return AuditSummary(
            n_audited=0,
            topic_agreement_pct=float("nan"),
            topic_cohens_kappa=float("nan"),
            direction_agreement_pct=float("nan"),
            direction_cohens_kappa=float("nan"),
            date_accuracy_pct=float("nan"),
            ambiguous_cases_count=0,
            confidence_calibration_df=empty_df,
            audit_detail_df=empty_df,
        )

    ann_df = pd.DataFrame([a.model_dump() for a in annotations]).drop_duplicates(
        subset=["event_id"], keep="last"
    )
    joined = extractions_df.merge(ann_df, on="event_id", how="inner")
    if joined.empty:
        return AuditSummary(
            n_audited=0,
            topic_agreement_pct=float("nan"),
            topic_cohens_kappa=float("nan"),
            direction_agreement_pct=float("nan"),
            direction_cohens_kappa=float("nan"),
            date_accuracy_pct=float("nan"),
            ambiguous_cases_count=0,
            confidence_calibration_df=empty_df,
            audit_detail_df=empty_df,
        )

    joined["topic_match"] = joined["topic"] == joined["human_topic"]
    joined["direction_match"] = (
        joined["direction_hypothesis"] == joined["human_direction_hypothesis"]
    )

    topic_acc = float(joined["topic_match"].mean() * 100.0)
    dir_acc = float(joined["direction_match"].mean() * 100.0)
    date_acc = float(joined["date_extraction_ok"].mean() * 100.0)
    topic_kappa = compute_cohens_kappa(
        joined["topic"].astype(str).tolist(),
        joined["human_topic"].astype(str).tolist(),
    )
    dir_kappa = compute_cohens_kappa(
        joined["direction_hypothesis"].astype(str).tolist(),
        joined["human_direction_hypothesis"].astype(str).tolist(),
    )

    # Chequear si la confianza verbal se corresponde con el acierto en dirección
    bins = [0.0, 0.55, 0.70, 1.01]
    labels = ["Baja (<0,55)", "Media (0,55–0,70)", "Alta (>0,70)"]
    joined["conf_bucket"] = pd.cut(
        joined["confidence"].astype(float),
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=False,
    )
    cal_rows: list[dict[str, Any]] = []
    for bucket, grp in joined.groupby("conf_bucket", observed=True):
        if grp.empty:
            continue
        mean_conf = float(grp["confidence"].mean())
        obs_acc = float(grp["direction_match"].mean())
        cal_rows.append(
            {
                "confidence_bucket": str(bucket),
                "n_obs": int(len(grp)),
                "mean_verbal_confidence": mean_conf,
                "observed_direction_agreement": obs_acc,
                "abs_gap": abs(mean_conf - obs_acc),
            }
        )

    return AuditSummary(
        n_audited=int(len(joined)),
        topic_agreement_pct=topic_acc,
        topic_cohens_kappa=topic_kappa,
        direction_agreement_pct=dir_acc,
        direction_cohens_kappa=dir_kappa,
        date_accuracy_pct=date_acc,
        ambiguous_cases_count=int(joined["is_ambiguous_case"].sum()),
        confidence_calibration_df=pd.DataFrame(cal_rows),
        audit_detail_df=joined,
    )
