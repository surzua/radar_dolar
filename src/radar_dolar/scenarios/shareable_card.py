"""Ficha compartible y reproducible de escenarios condicionales (Etapa 6).

Genera un identificador SHA-256 determinista, parámetros de URL validados,
payload JSON auditable y ficha en Markdown con todos los supuestos, horizonte,
versión del modelo, soporte empírico 2D y advertencia no causal.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from radar_dolar.scenarios.simulator import format_clp, format_signed_clp, format_usd
from radar_dolar.scenarios.support import SUPPORT_STATUS_LABELS, SupportAssessment, SupportStatus

NON_CAUSAL_SCENARIO_DISCLAIMER = (
    "Escenario condicional ilustrativo (no es pronóstico operativo ni efecto causal): "
    "muestra cómo se ha distribuido el USD/CLP ante variaciones comparables de cobre y "
    "dólar global dado el régimen actual. Uso educativo y de investigación; no constituye "
    "recomendación financiera ni cotización ejecutable."
)


@dataclass(frozen=True)
class ScenarioCard:
    """Ficha auditable y compartible de un escenario condicional USD/CLP."""

    scenario_hash: str
    scenarios_id: str
    data_version: str
    model_id: str
    model_name: str
    model_version: str
    model_generated_at_santiago: str
    cutoff_date: str
    horizon_obs: int
    reference_price_clp: float
    reference_copper_usd_lb: float
    reference_global_usd_index: float
    assumed_copper_pct: float
    assumed_copper_level_usd_lb: float
    assumed_global_usd_pct: float
    assumed_global_usd_level: float
    support_status: SupportStatus
    is_blocked: bool
    n_comparable_obs: int
    n_total_obs: int
    mahalanobis_distance: float
    mahalanobis_percentile: float
    inside_convex_hull: bool
    support_reason: str
    cond_price_q10: float | None
    cond_price_q50: float | None
    cond_price_q90: float | None
    cond_return_q10_pct: float | None
    cond_return_q50_pct: float | None
    cond_return_q90_pct: float | None
    uncond_price_q10: float | None
    uncond_price_q50: float | None
    uncond_price_q90: float | None
    emp_price_q10: float | None
    emp_price_q50: float | None
    emp_price_q90: float | None
    amount_usd: float | None = None
    disclaimer: str = NON_CAUSAL_SCENARIO_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"

    def to_query_params(self) -> dict[str, str]:
        """Parámetros compactos de URL para reproducir el mismo escenario en la app."""
        params = {
            "h": str(self.horizon_obs),
            "cu": f"{self.assumed_copper_pct:.1f}",
            "usdg": f"{self.assumed_global_usd_pct:.1f}",
            "model": self.model_id,
        }
        if self.amount_usd is not None and self.amount_usd > 0:
            params["usd"] = f"{self.amount_usd:.2f}"
        return params

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([self.to_dict()])

    def to_markdown(self) -> str:
        """Formatea la ficha lista para compartir en notas técnicas o redes."""
        status_label = SUPPORT_STATUS_LABELS.get(self.support_status, self.support_status)
        lines = [
            f"### Ficha de escenario condicional USD/CLP (`{self.scenario_hash}`)",
            "",
            f"- **Fecha de corte (estado base):** `{self.cutoff_date}` "
            f"(Dólar observado: `{format_clp(self.reference_price_clp, decimals=2)}`, "
            f"Cobre BML: `US$ {self.reference_copper_usd_lb:.4f}/lb`, "
            f"Dólar Global G6: `{self.reference_global_usd_index:.2f}`)",
            f"- **Horizonte:** `{self.horizon_obs}` observaciones hábiles BCCh",
            f"- **Supuestos futuros del escenario (no pronóstico):** "
            f"Cobre `{self.assumed_copper_pct:+.1f}%` "
            f"(`US$ {self.assumed_copper_level_usd_lb:.4f}/lb`) · "
            f"Dólar Global G6 `{self.assumed_global_usd_pct:+.1f}%` "
            f"(`{self.assumed_global_usd_level:.2f}`)",
            f"- **Modelo y versión:** `{self.model_name}` (`{self.model_id}` "
            f"v`{self.model_version}` · datos `{self.data_version}` · "
            f"generado `{self.model_generated_at_santiago[:19]}`)",
            f"- **Soporte estadístico 2D:** **{status_label}** "
            f"(`{self.n_comparable_obs}/{self.n_total_obs}` episodios comparables · "
            f"percentil Mahalanobis `{self.mahalanobis_percentile:.1f}%` · "
            f"en envolvente 2D: `{'Sí' if self.inside_convex_hull else 'No'}`)",
        ]

        if self.is_blocked or self.cond_price_q50 is None:
            lines.append(
                f"- **Resultado condicional:** **Bloqueado por falta de soporte histórico.** "
                f"{self.support_reason}"
            )
        else:
            assert self.cond_price_q10 is not None and self.cond_price_q90 is not None
            assert self.cond_return_q50_pct is not None
            lines.append(
                f"- **Distribución condicional estimada (banda 80%):** "
                f"`q10 = {format_clp(self.cond_price_q10, decimals=2)}` · "
                f"**`q50 = {format_clp(self.cond_price_q50, decimals=2)}` "
                f"(`{self.cond_return_q50_pct:+.2f}%`)** · "
                f"`q90 = {format_clp(self.cond_price_q90, decimals=2)}`"
            )
            if (
                self.uncond_price_q10 is not None
                and self.uncond_price_q50 is not None
                and self.uncond_price_q90 is not None
            ):
                lines.append(
                    f"- **Referencia incondicional al corte (sin suponer el futuro):** "
                    f"`[{format_clp(self.uncond_price_q10, decimals=2)}, "
                    f"{format_clp(self.uncond_price_q50, decimals=2)}, "
                    f"{format_clp(self.uncond_price_q90, decimals=2)}]`"
                )
            if (
                self.amount_usd is not None
                and self.amount_usd > 0
                and self.cond_price_q10 is not None
                and self.cond_price_q90 is not None
            ):
                ref_val = self.amount_usd * self.reference_price_clp
                q10_val = self.amount_usd * self.cond_price_q10
                q50_val = self.amount_usd * self.cond_price_q50
                q90_val = self.amount_usd * self.cond_price_q90
                lines.append(
                    f"- **Conversión ilustrativa para `{format_usd(self.amount_usd)}`:** "
                    f"mediana `{format_clp(q50_val)}` "
                    f"(`{format_signed_clp(q50_val - ref_val)}` vs. hoy), "
                    f"rango 80% `[{format_clp(q10_val)}, {format_clp(q90_val)}]`"
                )

        lines.extend(["", f"> {self.disclaimer}"])
        return "\n".join(lines) + "\n"


def compute_scenario_hash(
    *,
    scenarios_id: str,
    data_version: str,
    model_id: str,
    model_version: str,
    cutoff_date: str,
    horizon_obs: int,
    copper_pct: float,
    global_usd_pct: float,
) -> str:
    """Genera hash SHA-256 corto y determinista que identifica exactamente un escenario."""
    canonical = {
        "scenarios_id": str(scenarios_id),
        "data_version": str(data_version),
        "model_id": str(model_id),
        "model_version": str(model_version),
        "cutoff_date": str(cutoff_date),
        "horizon_obs": int(horizon_obs),
        "copper_pct": round(float(copper_pct), 4),
        "global_usd_pct": round(float(global_usd_pct), 4),
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def build_scenario_card(
    *,
    scenarios_id: str,
    data_version: str,
    model_id: str,
    model_name: str,
    model_version: str,
    model_generated_at_santiago: str,
    cutoff_date: str,
    horizon_obs: int,
    reference_price_clp: float,
    reference_copper_usd_lb: float,
    reference_global_usd_index: float,
    copper_pct: float,
    global_usd_pct: float,
    support: SupportAssessment,
    conditional_quantiles_return: tuple[float, float, float] | None,
    unconditional_quantiles_return: tuple[float, float, float] | None = None,
    amount_usd: float | None = None,
) -> ScenarioCard:
    """Ensambla una ``ScenarioCard`` auditable respetando el bloqueo fuera de soporte."""
    scen_hash = compute_scenario_hash(
        scenarios_id=scenarios_id,
        data_version=data_version,
        model_id=model_id,
        model_version=model_version,
        cutoff_date=cutoff_date,
        horizon_obs=horizon_obs,
        copper_pct=copper_pct,
        global_usd_pct=global_usd_pct,
    )

    if support.is_blocked or conditional_quantiles_return is None:
        cp10 = cp50 = cp90 = cr10 = cr50 = cr90 = None
    else:
        q10, q50, q90 = conditional_quantiles_return
        cp10 = reference_price_clp * math.exp(q10)
        cp50 = reference_price_clp * math.exp(q50)
        cp90 = reference_price_clp * math.exp(q90)
        cr10 = math.expm1(q10) * 100.0
        cr50 = math.expm1(q50) * 100.0
        cr90 = math.expm1(q90) * 100.0

    if unconditional_quantiles_return is not None:
        uq10, uq50, uq90 = unconditional_quantiles_return
        up10 = reference_price_clp * math.exp(uq10)
        up50 = reference_price_clp * math.exp(uq50)
        up90 = reference_price_clp * math.exp(uq90)
    else:
        up10 = up50 = up90 = None

    if (
        support.empirical_clp_return_q10 is not None
        and support.empirical_clp_return_q50 is not None
        and support.empirical_clp_return_q90 is not None
    ):
        ep10 = reference_price_clp * math.exp(support.empirical_clp_return_q10)
        ep50 = reference_price_clp * math.exp(support.empirical_clp_return_q50)
        ep90 = reference_price_clp * math.exp(support.empirical_clp_return_q90)
    else:
        ep10 = ep50 = ep90 = None

    return ScenarioCard(
        scenario_hash=scen_hash,
        scenarios_id=scenarios_id,
        data_version=data_version,
        model_id=model_id,
        model_name=model_name,
        model_version=model_version,
        model_generated_at_santiago=model_generated_at_santiago,
        cutoff_date=cutoff_date,
        horizon_obs=int(horizon_obs),
        reference_price_clp=float(reference_price_clp),
        reference_copper_usd_lb=float(reference_copper_usd_lb),
        reference_global_usd_index=float(reference_global_usd_index),
        assumed_copper_pct=float(copper_pct),
        assumed_copper_level_usd_lb=float(reference_copper_usd_lb * (1.0 + copper_pct / 100.0)),
        assumed_global_usd_pct=float(global_usd_pct),
        assumed_global_usd_level=float(reference_global_usd_index * (1.0 + global_usd_pct / 100.0)),
        support_status=support.status,
        is_blocked=support.is_blocked,
        n_comparable_obs=support.n_comparable_obs,
        n_total_obs=support.n_total_obs,
        mahalanobis_distance=support.mahalanobis_distance,
        mahalanobis_percentile=support.mahalanobis_percentile,
        inside_convex_hull=support.inside_convex_hull,
        support_reason=support.reason,
        cond_price_q10=cp10,
        cond_price_q50=cp50,
        cond_price_q90=cp90,
        cond_return_q10_pct=cr10,
        cond_return_q50_pct=cr50,
        cond_return_q90_pct=cr90,
        uncond_price_q10=up10,
        uncond_price_q50=up50,
        uncond_price_q90=up90,
        emp_price_q10=ep10,
        emp_price_q50=ep50,
        emp_price_q90=ep90,
        amount_usd=float(amount_usd) if amount_usd is not None and amount_usd > 0 else None,
    )


def parse_scenario_query_params(
    params: Mapping[str, Any],
    *,
    allowed_horizons: tuple[int, ...],
    allowed_models: tuple[str, ...],
    default_horizon: int = 5,
    default_model: str = "conditional_linear_qr",
) -> dict[str, Any]:
    """Valida y normaliza query params de URL para restaurar un escenario compartido."""

    def _first(key: str) -> str | None:
        val = params.get(key)
        if val is None:
            return None
        if isinstance(val, (list, tuple)):
            return str(val[0]) if val else None
        return str(val)

    horizon = default_horizon
    raw_h = _first("h")
    if raw_h is not None:
        try:
            cand_h = int(raw_h)
            if cand_h in allowed_horizons:
                horizon = cand_h
        except ValueError:
            pass

    cu_pct = 0.0
    raw_cu = _first("cu")
    if raw_cu is not None:
        try:
            cand_cu = float(raw_cu)
            if math.isfinite(cand_cu) and -90.0 < cand_cu < 200.0:
                cu_pct = round(cand_cu, 1)
        except ValueError:
            pass

    usdg_pct = 0.0
    raw_usdg = _first("usdg")
    if raw_usdg is not None:
        try:
            cand_u = float(raw_usdg)
            if math.isfinite(cand_u) and -50.0 < cand_u < 100.0:
                usdg_pct = round(cand_u, 1)
        except ValueError:
            pass

    model_id = default_model
    raw_model = _first("model")
    if raw_model is not None and raw_model in allowed_models:
        model_id = raw_model

    amount_usd = 1000.0
    raw_usd = _first("usd")
    if raw_usd is not None:
        try:
            cand_usd = float(raw_usd)
            if math.isfinite(cand_usd) and 1.0 <= cand_usd <= 1_000_000_000.0:
                amount_usd = round(cand_usd, 2)
        except ValueError:
            pass

    return {
        "horizon_obs": horizon,
        "copper_pct": cu_pct,
        "global_usd_pct": usdg_pct,
        "model_id": model_id,
        "amount_usd": amount_usd,
    }
