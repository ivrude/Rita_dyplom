"""Малосвітовість: σ = (C / C_rand) / (L / L_rand) (Humphries, Gurney, 2008).

C — транзитивність, L — середня довжина шляху (BFS із вибіркових джерел), C_rand і L_rand —
середні за n_null реалізаціями G(n, m) з тими самими n і m. Довірчий інтервал σ —
2.5–97.5 % перцентилі σ_i за окремими реалізаціями нуля.
"""
from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np

from pps.metrics.properties import effective_diameter
from pps.patterns.nulls import erdos_renyi
from pps.patterns.stats import mean_path_length, to_igraph


def small_world(
    G: nx.Graph, n_null: int = 5, n_sources: int = 200, seed: int = 0
) -> dict[str, Any]:
    n, m = G.number_of_nodes(), G.number_of_edges()
    C = float(to_igraph(G).transitivity_undirected()) if m else 0.0
    L = mean_path_length(G, n_sources, seed)
    c_null, l_null = [], []
    for i in range(n_null):
        R = erdos_renyi(G, seed + i)
        c_null.append(float(to_igraph(R).transitivity_undirected()) if m else 0.0)
        l_null.append(mean_path_length(R, n_sources, seed + i))
    c_arr, l_arr = np.asarray(c_null), np.asarray(l_null)
    # Аналітичні наближення G(n, m), якщо в малих нулях не трапилося жодного трикутника
    k_mean = 2 * m / n if n else 0.0
    c_fallback = k_mean / n if n else 0.0
    c_arr = np.where(c_arr > 0, c_arr, c_fallback)
    C_rand = float(c_arr.mean()) if n_null else c_fallback
    L_rand = float(l_arr.mean()) if n_null else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = (C / C_rand) / (L / L_rand) if C_rand > 0 and L > 0 and L_rand > 0 else np.nan
        sig_i = (C / c_arr) / (L / l_arr) if L > 0 else np.full(len(c_arr), np.nan)
    finite = sig_i[np.isfinite(sig_i)]
    ci = (
        (float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)))
        if len(finite) else (float("nan"), float("nan"))
    )
    return {
        "C": C, "L": L, "C_rand": C_rand, "L_rand": L_rand,
        "gamma_C": C / C_rand if C_rand > 0 else float("nan"),
        "lambda_L": L / L_rand if L_rand > 0 else float("nan"),
        "sigma": float(sigma), "sigma_ci": ci,
        "eff_diameter": effective_diameter(G, seed=seed, n_sources=n_sources),
    }


def small_world_verdict(sw: dict[str, Any], max_lambda: float = 2.0) -> str:
    """accepted: нижня межа ДІ σ > 1 і L/L_rand < max_lambda; rejected: верхня межа σ ≤ 1."""
    lo, hi = sw["sigma_ci"]
    if not np.isfinite(sw["sigma"]):
        return "inconclusive"
    if np.isfinite(hi) and hi <= 1.0:
        return "rejected"
    if np.isfinite(lo) and lo > 1.0 and sw["lambda_L"] < max_lambda:
        return "accepted"
    return "inconclusive"
