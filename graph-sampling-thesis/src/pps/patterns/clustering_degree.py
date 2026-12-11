"""Ієрархічність кластеризації: C(k) ~ k^(−α) (Ravasz, Barabási, 2003).

Це саме ієрархічність КЛАСТЕРИЗАЦІЇ (локальна кластеризація спадає зі степенем), а не
ієрархічна організація спільнот (вкладені спільноти, ієрархічна модулярність) — це різні
явища; останнє в каталог не входить (лише перспектива).

α — зважена МНК-регресія log C(k) на log k (ваги — кількість вузлів зі степенем k), лише
точки з k ≥ k_min і C(k) > 0.
"""
from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
from scipy import stats

from pps.metrics.properties import degree_sequence, local_clustering


def clustering_spectrum(G: nx.Graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(k, C(k), кількість вузлів зі степенем k) для k ≥ 2."""
    deg = degree_sequence(G)
    cl = local_clustering(G)
    mask = deg >= 2
    ks, inv, counts = np.unique(deg[mask], return_inverse=True, return_counts=True)
    ck = np.bincount(inv, weights=cl[mask], minlength=len(ks)) / np.maximum(counts, 1)
    return ks, ck, counts


def weighted_loglog_fit(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> dict[str, float]:
    """log y = a + b·log x, зважений МНК; повертає b, se(b), 95 % ДІ, R²."""
    nan = float("nan")
    if len(x) < 3:
        return {"slope": nan, "se": nan, "ci_low": nan, "ci_high": nan, "r2": nan, "points": len(x)}
    lx, ly = np.log(x), np.log(y)
    w = w / w.mean()
    X = np.column_stack((np.ones_like(lx), lx))
    XtW = X.T * w
    cov0 = np.linalg.inv(XtW @ X)
    beta = cov0 @ (XtW @ ly)
    resid = ly - X @ beta
    dof = len(x) - 2
    s2 = float(np.sum(w * resid**2) / dof)
    se = float(np.sqrt(s2 * cov0[1, 1]))
    t = float(stats.t.ppf(0.975, dof))
    ybar = np.sum(w * ly) / np.sum(w)
    ss_tot = float(np.sum(w * (ly - ybar) ** 2))
    r2 = 1.0 - float(np.sum(w * resid**2)) / ss_tot if ss_tot > 0 else nan
    b = float(beta[1])
    return {"slope": b, "se": se, "ci_low": b - t * se, "ci_high": b + t * se, "r2": r2,
            "points": len(x)}


def hierarchy_exponent(G: nx.Graph, k_min: int = 2) -> dict[str, Any]:
    """α (C(k) ~ k^−α) з ДІ та середня локальна кластеризація."""
    ks, ck, counts = clustering_spectrum(G)
    keep = (ks >= k_min) & (ck > 0)
    fit = weighted_loglog_fit(ks[keep].astype(float), ck[keep], counts[keep].astype(float))
    cl = local_clustering(G)
    return {
        "alpha": -fit["slope"], "alpha_se": fit["se"],
        "alpha_ci": (-fit["ci_high"], -fit["ci_low"]), "r2": fit["r2"],
        "points": fit["points"], "C_avg": float(cl.mean()) if len(cl) else 0.0,
    }


def hierarchy_verdict(h: dict[str, Any], z_clustering: float, z_thr: float = 2.0) -> str:
    """Ієрархічність кластеризації.

    accepted — ДІ α > 0 і C̄ значуще вища за нуль зі збереженням степенів (z > z_thr);
    rejected — ДІ α ≤ 0 (верхня межа ≤ 0) або C̄ значуще НИЖЧА за нуль (z < −z_thr);
    inconclusive — решта, зокрема коли z не значуще (H0 не відхилено).
    """
    lo, hi = h["alpha_ci"]
    if np.isfinite(hi) and hi <= 0:
        return "rejected"
    if np.isfinite(z_clustering) and z_clustering < -z_thr:
        return "rejected"
    if np.isfinite(lo) and lo > 0 and np.isfinite(z_clustering) and z_clustering > z_thr:
        return "accepted"
    return "inconclusive"
