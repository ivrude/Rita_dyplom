"""Швидкі параметри закономірностей θ(G) без нульових моделей і бутстрепу.

Для порівняння графа з поданням (E12), відновлення параметрів (E13) і цільової функції
корекції на закономірностях (pps_patterns): кожен параметр рахується за секунди навіть
для вибірок у сотні тисяч ребер.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from pps.metrics.properties import degree_sequence, effective_diameter
from pps.patterns.assort import degree_correlations
from pps.patterns.clustering_degree import hierarchy_exponent
from pps.patterns.powerlaw_fit import compare_alternatives, fit_power_law
from pps.patterns.stats import louvain, mean_path_length, to_igraph

PARAMS: tuple[str, ...] = (
    "k_mean", "gamma", "k_min", "R_exp", "R_logn",
    "C", "C_avg", "alpha", "r", "mu", "Q", "k_max", "k_max_norm", "L", "eff_diameter",
)
# Параметри, для яких відхилення міряється різницею, а не відношенням (знак / близькість до 0)
SIGNED: frozenset[str] = frozenset({"alpha", "r", "mu", "R_exp", "R_logn"})


def pattern_params(
    G: nx.Graph, seed: int = 0, n_sources: int = 100, alternatives: bool = True
) -> dict[str, float]:
    """θ(G): параметри каталогу закономірностей.

    R_exp, R_logn — LR-статистики степеневого закону проти експоненційного й логнормального,
    поділені на розмір хвоста (порівнянні між графами різного розміру).
    """
    nan = float("nan")
    n, m = G.number_of_nodes(), G.number_of_edges()
    out = dict.fromkeys(PARAMS, nan)
    if n == 0 or m == 0:
        return out
    out["k_mean"] = 2 * m / n
    deg = degree_sequence(G)
    fit = fit_power_law(deg)
    out["gamma"], out["k_min"] = fit.gamma, float(fit.k_min)
    if alternatives and fit.n_tail >= 2:
        comps = compare_alternatives(deg, fit)
        out["R_exp"] = comps["exponential"].R / fit.n_tail
        out["R_logn"] = comps["lognormal"].R / fit.n_tail
    g = to_igraph(G)
    out["C"] = float(g.transitivity_undirected())
    h = hierarchy_exponent(G)
    out["C_avg"], out["alpha"] = h["C_avg"], h["alpha"]
    dc = degree_correlations(G)
    out["r"], out["mu"] = dc["r"], dc["mu"]
    out["Q"] = float(louvain(g, seed).modularity)
    k_max = float(max(g.coreness()))
    out["k_max"], out["k_max_norm"] = k_max, k_max / out["k_mean"]
    out["L"] = mean_path_length(G, n_sources, seed)
    out["eff_diameter"] = effective_diameter(G, seed=seed, n_sources=n_sources)
    return {k: float(v) for k, v in out.items()}


def deviation(theta_s: float, theta_g: float, name: str) -> float:
    """Відхилення параметра подання від параметра G: різниця для SIGNED, інакше S/G − 1."""
    if not (np.isfinite(theta_s) and np.isfinite(theta_g)):
        return float("nan")
    if name in SIGNED:
        return theta_s - theta_g
    return theta_s / theta_g - 1.0 if theta_g != 0 else float("nan")
