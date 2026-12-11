"""Кореляції степенів: асортативність r (Newman, 2002) і k_nn(k) (Pastor-Satorras et al., 2001).

r — коефіцієнт Пірсона степенів на кінцях ребер; стандартна похибка — джекнайф за ребрами
(формула Ньюмана, обчислюється векторно). k_nn(k) — середній степінь сусідів вузлів
степеня k; μ — нахил log k_nn від log k (k_nn ~ k^μ).
"""
from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np

from pps.patterns.clustering_degree import weighted_loglog_fit
from pps.patterns.nulls import edge_arrays


def _r_from_sums(a: np.ndarray, b: np.ndarray, c: np.ndarray, m: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        num = a / m - (b / m) ** 2
        den = c / m - (b / m) ** 2
        return np.where(den > 0, num / den, np.nan)


def assortativity(G: nx.Graph) -> dict[str, float]:
    """r, джекнайф-похибка σ_r і 95 % ДІ."""
    nodes, u, v = edge_arrays(G)
    nan = float("nan")
    if len(u) < 2:
        return {"r": nan, "r_se": nan, "r_ci": (nan, nan)}
    deg = np.bincount(np.concatenate((u, v)), minlength=len(nodes)).astype(np.float64)
    x, y = deg[u], deg[v]
    ai, bi, ci = x * y, (x + y) / 2.0, (x**2 + y**2) / 2.0
    A, B, C, M = ai.sum(), bi.sum(), ci.sum(), float(len(u))
    r = float(_r_from_sums(np.array([A]), np.array([B]), np.array([C]), np.array([M]))[0])
    r_i = _r_from_sums(A - ai, B - bi, C - ci, np.full(len(u), M - 1.0))
    se = float(np.sqrt(np.nansum((r_i - r) ** 2))) if np.isfinite(r) else nan
    return {"r": r, "r_se": se, "r_ci": (r - 1.96 * se, r + 1.96 * se)}


def knn_spectrum(G: nx.Graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(k, k_nn(k), кількість вузлів) для k ≥ 1."""
    nodes, u, v = edge_arrays(G)
    n = len(nodes)
    deg = np.bincount(np.concatenate((u, v)), minlength=n).astype(np.float64)
    nbr_sum = np.bincount(u, weights=deg[v], minlength=n) + np.bincount(v, weights=deg[u],
                                                                         minlength=n)
    mask = deg > 0
    knn = nbr_sum[mask] / deg[mask]
    ks, inv, counts = np.unique(deg[mask].astype(np.int64), return_inverse=True,
                                return_counts=True)
    return ks, np.bincount(inv, weights=knn) / counts, counts


def degree_correlations(G: nx.Graph) -> dict[str, Any]:
    out: dict[str, Any] = dict(assortativity(G))
    ks, knn, counts = knn_spectrum(G)
    fit = weighted_loglog_fit(ks.astype(float), knn, counts.astype(float))
    out.update({"mu": fit["slope"], "mu_ci": (fit["ci_low"], fit["ci_high"])})
    return out


R_EQUIV = 0.05         # зона еквівалентності нулю для r


def assortativity_verdict(a: dict[str, Any], z_r: float, z_thr: float = 2.0,
                          r_equiv: float = R_EQUIV) -> str:
    """Кореляції степенів (асортативна або дисасортативна змішаність).

    accepted — ДІ r не містить 0 і |z| > z_thr відносно перестановки ребер;
    rejected — ДІ r повністю в зоні еквівалентності (−r_equiv; r_equiv): є докази, що
    кореляція практично нульова (тест еквівалентності, а не «ДІ містить 0»);
    inconclusive — решта.
    """
    lo, hi = a["r_ci"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "inconclusive"
    if -r_equiv < lo and hi < r_equiv:
        return "rejected"
    if (lo > 0 or hi < 0) and np.isfinite(z_r) and abs(z_r) > z_thr:
        return "accepted"
    return "inconclusive"
