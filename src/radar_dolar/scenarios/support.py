"""Evaluador de soporte estadístico conjunto en 2D y bloqueo anti-extrapolación (Etapa 6).

Valida si una combinación hipotética ``(Δ% Cobre, Δ% Dólar Global)`` a horizonte ``h``
tiene respaldo suficiente en las observaciones históricas maduras, evitando extrapolaciones
engañosas tanto en rangos marginales como en combinaciones diagonales improbables
(dado que cobre y dólar global exhiben correlación negativa).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from radar_dolar.features.conditional import (
    log_return_to_pct_change,
    pct_change_to_log_return,
)

SupportStatus = Literal["supported", "low_support", "out_of_support_blocked"]

SUPPORT_STATUS_LABELS: dict[SupportStatus, str] = {
    "supported": "Soporte histórico alto",
    "low_support": "Soporte limitado (cola histórica)",
    "out_of_support_blocked": "Fuera de soporte — Extrapolación bloqueada",
}


@dataclass(frozen=True)
class SupportConfig:
    """Parámetros congelados del guardián de soporte conjunto 2D."""

    neighbor_radius_std: float = 0.75
    min_neighbors_allowed: int = 5
    high_support_neighbors: int = 25
    high_support_mahalanobis_quantile: float = 0.95
    max_mahalanobis_quantile: float = 0.995
    max_comparable_examples: int = 15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SupportAssessment:
    """Diagnóstico auditable del soporte empírico para un escenario 2D."""

    status: SupportStatus
    is_blocked: bool
    n_total_obs: int
    n_comparable_obs: int
    comparable_share_pct: float
    mahalanobis_distance: float
    mahalanobis_percentile: float
    inside_convex_hull: bool
    copper_historical_percentile: float
    global_usd_historical_percentile: float
    copper_range_p01_p99_pct: tuple[float, float]
    global_usd_range_p01_p99_pct: tuple[float, float]
    empirical_clp_return_q10: float | None
    empirical_clp_return_q50: float | None
    empirical_clp_return_q90: float | None
    nearest_supported_copper_pct: float
    nearest_supported_global_usd_pct: float
    reason: str
    comparable_episodes_df: pd.DataFrame


def _point_in_convex_hull(point: np.ndarray, hull: ConvexHull | None, tol: float = 1e-10) -> bool:
    if hull is None:
        return True
    # Cada fila de hull.equations es [a, b, c] tal que a*x + b*y + c <= 0 dentro de la envolvente
    vals = hull.equations[:, :-1] @ point + hull.equations[:, -1]
    return bool(np.all(vals <= tol))


class ScenarioSupportEvaluator:
    """Evalúa soporte empírico conjunto en 2D sobre episodios maduros de un horizonte ``h``."""

    def __init__(
        self,
        episodes_df: pd.DataFrame,
        *,
        config: SupportConfig | None = None,
    ) -> None:
        required = {"scenario_copper_return", "scenario_global_usd_return", "actual_return"}
        if episodes_df.empty or not required.issubset(episodes_df.columns):
            msg = f"episodes_df debe contener al menos {sorted(required)} y no estar vacío."
            raise ValueError(msg)

        self.config = config or SupportConfig()
        work = episodes_df.copy().reset_index(drop=True)
        pts = work[["scenario_copper_return", "scenario_global_usd_return"]].to_numpy(dtype=float)
        finite_mask = np.all(np.isfinite(pts), axis=1) & np.isfinite(
            work["actual_return"].to_numpy(dtype=float)
        )
        work = work.loc[finite_mask].reset_index(drop=True)
        if len(work) < max(4, self.config.min_neighbors_allowed):
            msg = f"Se requieren al menos {max(4, self.config.min_neighbors_allowed)} episodios."
            raise ValueError(msg)

        self.episodes_df = work
        self._points = work[["scenario_copper_return", "scenario_global_usd_return"]].to_numpy(
            dtype=float
        )
        self._clp_returns = work["actual_return"].to_numpy(dtype=float)

        self._mean = np.mean(self._points, axis=0)
        raw_std = np.std(self._points, axis=0, ddof=1)
        self._std = np.where(raw_std > 1e-8, raw_std, 1e-4)

        cov = np.cov(self._points, rowvar=False)
        cov = np.atleast_2d(cov) + np.eye(2) * 1e-10
        self._cov = cov
        self._inv_cov = np.linalg.inv(cov)

        diffs = self._points - self._mean
        maha_sq = np.einsum("ij,jk,ik->i", diffs, self._inv_cov, diffs)
        self._hist_maha = np.sqrt(np.maximum(maha_sq, 0.0))
        self._maha_high_thresh = float(
            np.quantile(self._hist_maha, self.config.high_support_mahalanobis_quantile)
        )
        self._maha_max_thresh = float(
            np.quantile(self._hist_maha, self.config.max_mahalanobis_quantile)
        )

        self._hull: ConvexHull | None = None
        if len(self._points) >= 4:
            try:
                self._hull = ConvexHull(self._points)
            except QhullError:
                self._hull = None

        cu_pct_all = np.expm1(self._points[:, 0]) * 100.0
        usdg_pct_all = np.expm1(self._points[:, 1]) * 100.0
        self._cu_p01_p99 = (
            float(np.quantile(cu_pct_all, 0.01)),
            float(np.quantile(cu_pct_all, 0.99)),
        )
        self._usdg_p01_p99 = (
            float(np.quantile(usdg_pct_all, 0.01)),
            float(np.quantile(usdg_pct_all, 0.99)),
        )

    @property
    def n_total_obs(self) -> int:
        return len(self._points)

    @property
    def slider_bounds_pct(self) -> dict[str, tuple[float, float]]:
        """Límites cómodos para controles UI (incluyendo margen externo para probar el bloqueo)."""
        cu_pct = np.expm1(self._points[:, 0]) * 100.0
        usdg_pct = np.expm1(self._points[:, 1]) * 100.0
        cu_span = max(2.0, float(np.quantile(cu_pct, 0.995) - np.quantile(cu_pct, 0.005)))
        usdg_span = max(1.0, float(np.quantile(usdg_pct, 0.995) - np.quantile(usdg_pct, 0.005)))

        cu_lo = max(-45.0, round(float(np.min(cu_pct)) - 0.20 * cu_span, 1))
        cu_hi = min(60.0, round(float(np.max(cu_pct)) + 0.20 * cu_span, 1))
        usdg_lo = max(-25.0, round(float(np.min(usdg_pct)) - 0.20 * usdg_span, 1))
        usdg_hi = min(25.0, round(float(np.max(usdg_pct)) + 0.20 * usdg_span, 1))
        return {
            "copper_pct": (cu_lo, cu_hi),
            "global_usd_pct": (usdg_lo, usdg_hi),
        }

    def _std_distances(self, point: np.ndarray) -> np.ndarray:
        scaled = (self._points - point) / self._std
        return np.sqrt(np.sum(scaled * scaled, axis=1))

    def _mahalanobis(self, point: np.ndarray) -> float:
        diff = point - self._mean
        val = float(diff @ self._inv_cov @ diff)
        return math.sqrt(max(val, 0.0))

    def _is_point_blocked(self, point: np.ndarray) -> bool:
        d_std = self._std_distances(point)
        n_comp = int(np.sum(d_std <= self.config.neighbor_radius_std))
        d_maha = self._mahalanobis(point)
        in_hull = _point_in_convex_hull(point, self._hull)
        return (n_comp < self.config.min_neighbors_allowed) or (
            (not in_hull) and (d_maha > self._maha_max_thresh)
        )

    def _find_nearest_supported_point(self, target_point: np.ndarray) -> tuple[float, float]:
        """Proyecta un punto fuera de soporte al escenario soportado más cercano."""
        # Búsqueda binaria sobre el segmento desde el centroide histórico hasta el punto pedido
        center = self._mean
        if not self._is_point_blocked(target_point):
            return (
                log_return_to_pct_change(float(target_point[0])),
                log_return_to_pct_change(float(target_point[1])),
            )

        if not self._is_point_blocked(center):
            lo, hi = 0.0, 1.0
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                cand = center + mid * (target_point - center)
                if not self._is_point_blocked(cand):
                    lo = mid
                else:
                    hi = mid
            # Verificar que el punto redondeado a precisión de slider (0,1%) siga desbloqueado
            for shrink in (1.0, 0.97, 0.94, 0.90, 0.85, 0.75, 0.50, 0.0):
                cand = center + (lo * shrink) * (target_point - center)
                cu_r = round(log_return_to_pct_change(float(cand[0])), 1)
                usdg_r = round(log_return_to_pct_change(float(cand[1])), 1)
                rounded_pt = np.array(
                    [pct_change_to_log_return(cu_r), pct_change_to_log_return(usdg_r)],
                    dtype=float,
                )
                if not self._is_point_blocked(rounded_pt):
                    return cu_r, usdg_r
            return (
                round(log_return_to_pct_change(float(center[0])), 1),
                round(log_return_to_pct_change(float(center[1])), 1),
            )

        # Respaldo determinista: observación histórica más cercana con vecinos suficientes
        d_std = self._std_distances(target_point)
        order = np.argsort(d_std)
        for idx in order[: min(100, len(order))]:
            cand = self._points[int(idx)]
            if not self._is_point_blocked(cand):
                return (
                    round(log_return_to_pct_change(float(cand[0])), 2),
                    round(log_return_to_pct_change(float(cand[1])), 2),
                )
        return (
            round(log_return_to_pct_change(float(center[0])), 2),
            round(log_return_to_pct_change(float(center[1])), 2),
        )

    def evaluate(self, copper_pct: float, global_usd_pct: float) -> SupportAssessment:
        """Evalúa soporte 2D, cuantiles empíricos de vecinos y eventual bloqueo."""
        r_cu = pct_change_to_log_return(copper_pct)
        r_usdg = pct_change_to_log_return(global_usd_pct)
        point = np.array([r_cu, r_usdg], dtype=float)

        d_std = self._std_distances(point)
        neighbor_mask = d_std <= self.config.neighbor_radius_std
        n_comp = int(np.sum(neighbor_mask))
        share_pct = (n_comp / self.n_total_obs) * 100.0

        d_maha = self._mahalanobis(point)
        maha_pct = float(np.mean(self._hist_maha <= d_maha) * 100.0)
        in_hull = _point_in_convex_hull(point, self._hull)

        cu_pct_rank = float(np.mean(self._points[:, 0] <= r_cu) * 100.0)
        usdg_pct_rank = float(np.mean(self._points[:, 1] <= r_usdg) * 100.0)

        is_blocked = (n_comp < self.config.min_neighbors_allowed) or (
            (not in_hull) and (d_maha > self._maha_max_thresh)
        )
        if is_blocked:
            status: SupportStatus = "out_of_support_blocked"
            reasons: list[str] = []
            if n_comp < self.config.min_neighbors_allowed:
                reasons.append(
                    f"solo existen {n_comp} episodios históricos comparables en la vecindad 2D "
                    f"(mínimo exigido: {self.config.min_neighbors_allowed})"
                )
            if not in_hull and d_maha > self._maha_max_thresh:
                reasons.append(
                    f"cae fuera de la envolvente histórica 2D y supera el percentil "
                    f"{self.config.max_mahalanobis_quantile * 100:.1f}% de distancia de Mahalanobis"
                )
            reason = (
                "Extrapolación bloqueada: " + " y ".join(reasons) + ". "
                "Ajusta el escenario hacia la nube histórica comparable."
            )
        elif (
            n_comp < self.config.high_support_neighbors
            or d_maha > self._maha_high_thresh
            or not in_hull
        ):
            status = "low_support"
            reason = (
                f"Escenario en zona de cola histórica: respaldado por {n_comp} observaciones "
                f"comparables ({share_pct:.1f}% del historial; percentil Mahalanobis "
                f"{maha_pct:.1f}%). Interpreta las bandas con mayor cautela."
            )
        else:
            status = "supported"
            reason = (
                f"Escenario bien respaldado por {n_comp} observaciones históricas comparables "
                f"({share_pct:.1f}% del historial; dentro del contorno 95% conjunto)."
            )

        if n_comp >= self.config.min_neighbors_allowed:
            local_clp = self._clp_returns[neighbor_mask]
            emp_q10, emp_q50, emp_q90 = (
                float(np.quantile(local_clp, 0.10)),
                float(np.quantile(local_clp, 0.50)),
                float(np.quantile(local_clp, 0.90)),
            )
        else:
            emp_q10 = emp_q50 = emp_q90 = None

        nearest_cu_pct, nearest_usdg_pct = self._find_nearest_supported_point(point)

        # Seleccionar episodios más cercanos (priorizando los que caen dentro de la vecindad)
        order = np.argsort(d_std)
        chosen_idx = (
            order[d_std[order] <= self.config.neighbor_radius_std][
                : self.config.max_comparable_examples
            ]
            if n_comp > 0
            else order[: min(5, len(order))]
        )
        comp_df = self.episodes_df.iloc[chosen_idx].copy().reset_index(drop=True)
        comp_df["distance_std"] = d_std[chosen_idx]
        comp_df["within_radius"] = d_std[chosen_idx] <= self.config.neighbor_radius_std
        comp_df["copper_change_pct"] = np.expm1(comp_df["scenario_copper_return"]) * 100.0
        comp_df["global_usd_change_pct"] = np.expm1(comp_df["scenario_global_usd_return"]) * 100.0
        comp_df["clp_change_pct"] = np.expm1(comp_df["actual_return"]) * 100.0

        return SupportAssessment(
            status=status,
            is_blocked=is_blocked,
            n_total_obs=self.n_total_obs,
            n_comparable_obs=n_comp,
            comparable_share_pct=share_pct,
            mahalanobis_distance=d_maha,
            mahalanobis_percentile=maha_pct,
            inside_convex_hull=in_hull,
            copper_historical_percentile=cu_pct_rank,
            global_usd_historical_percentile=usdg_pct_rank,
            copper_range_p01_p99_pct=self._cu_p01_p99,
            global_usd_range_p01_p99_pct=self._usdg_p01_p99,
            empirical_clp_return_q10=emp_q10,
            empirical_clp_return_q50=emp_q50,
            empirical_clp_return_q90=emp_q90,
            nearest_supported_copper_pct=nearest_cu_pct,
            nearest_supported_global_usd_pct=nearest_usdg_pct,
            reason=reason,
            comparable_episodes_df=comp_df,
        )

    def mahalanobis_ellipse_pct(
        self,
        *,
        quantile: float = 0.95,
        n_points: int = 120,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retorna coordenadas ``(cu_pct, usdg_pct)`` del contorno empírico de Mahalanobis."""
        radius = float(np.quantile(self._hist_maha, quantile))
        eigvals, eigvecs = np.linalg.eigh(self._cov)
        eigvals = np.maximum(eigvals, 1e-12)
        angles = np.linspace(0.0, 2.0 * math.pi, n_points)
        unit_circle = np.vstack([np.cos(angles), np.sin(angles)])
        transform = eigvecs @ np.diag(np.sqrt(eigvals) * radius)
        ellipse_log = (transform @ unit_circle).T + self._mean
        return np.expm1(ellipse_log[:, 0]) * 100.0, np.expm1(ellipse_log[:, 1]) * 100.0

    def neighbor_ellipse_pct(
        self,
        copper_pct: float,
        global_usd_pct: float,
        *,
        n_points: int = 80,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retorna la curva de la vecindad local ``d_std == neighbor_radius_std`` en %."""
        center = np.array(
            [pct_change_to_log_return(copper_pct), pct_change_to_log_return(global_usd_pct)],
            dtype=float,
        )
        angles = np.linspace(0.0, 2.0 * math.pi, n_points)
        cu_log = center[0] + self.config.neighbor_radius_std * self._std[0] * np.cos(angles)
        usdg_log = center[1] + self.config.neighbor_radius_std * self._std[1] * np.sin(angles)
        return np.expm1(cu_log) * 100.0, np.expm1(usdg_log) * 100.0

    def convex_hull_polygon_pct(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Retorna vértices cerrados del ``ConvexHull`` 2D en porcentajes."""
        if self._hull is None:
            return None
        verts = np.append(self._hull.vertices, self._hull.vertices[0])
        pts = self._points[verts]
        return np.expm1(pts[:, 0]) * 100.0, np.expm1(pts[:, 1]) * 100.0

    def build_historical_presets(self) -> list[dict[str, Any]]:
        """Construye presets macroeconómicos anclados a cuantiles empíricos del horizonte."""
        cu_pct = np.expm1(self._points[:, 0]) * 100.0
        usdg_pct = np.expm1(self._points[:, 1]) * 100.0
        cu_p10 = round(float(np.quantile(cu_pct, 0.10)), 1)
        cu_p90 = round(float(np.quantile(cu_pct, 0.90)), 1)
        usdg_p10 = round(float(np.quantile(usdg_pct, 0.10)), 1)
        usdg_p90 = round(float(np.quantile(usdg_pct, 0.90)), 1)

        raw_presets = [
            (
                "neutral",
                "Base neutral (0% / 0%)",
                0.0,
                0.0,
                "Sin variación supuesta de cobre ni dólar global durante el horizonte.",
            ),
            (
                "favorable_clp",
                f"Viento a favor CLP (Cu {cu_p90:+.1f}% / USDG {usdg_p10:+.1f}%)",
                cu_p90,
                usdg_p10,
                "Percentil 90 histórico de cobre y percentil 10 de dólar global.",
            ),
            (
                "adverso_clp",
                f"Shock externo adverso (Cu {cu_p10:+.1f}% / USDG {usdg_p90:+.1f}%)",
                cu_p10,
                usdg_p90,
                "Percentil 10 histórico de cobre y percentil 90 de dólar global.",
            ),
            (
                "solo_cobre",
                f"Caída de cobre aislada (Cu {cu_p10:+.1f}% / USDG 0,0%)",
                cu_p10,
                0.0,
                "Percentil 10 histórico de cobre con dólar global sin cambio.",
            ),
            (
                "solo_dolar_global",
                f"Fortalecimiento dólar global (Cu 0,0% / USDG {usdg_p90:+.1f}%)",
                0.0,
                usdg_p90,
                "Percentil 90 histórico de dólar global con cobre sin cambio.",
            ),
        ]

        presets: list[dict[str, Any]] = []
        for preset_id, label, cu_val, usdg_val, desc in raw_presets:
            assessment = self.evaluate(cu_val, usdg_val)
            final_cu = assessment.nearest_supported_copper_pct if assessment.is_blocked else cu_val
            final_usdg = (
                assessment.nearest_supported_global_usd_pct if assessment.is_blocked else usdg_val
            )
            presets.append(
                {
                    "preset_id": preset_id,
                    "label": label,
                    "copper_pct": round(float(final_cu), 1),
                    "global_usd_pct": round(float(final_usdg), 1),
                    "description": desc,
                }
            )
        return presets
