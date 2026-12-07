"""Мезоструктура: спільноти (модулярність Q), ядро й периферія (k-ядра), ущільнення m ~ n^a."""
from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import Any

import networkx as nx
import numpy as np

from pps._csr import to_csr
from pps.patterns.clustering_degree import weighted_loglog_fit
from pps.patterns.stats import louvain, to_igraph


def community_structure(G: nx.Graph, seed: int = 0) -> dict[str, Any]:
    """Q Лувена, кількість спільнот, частка найбільшої, медіанний розмір."""
    g = to_igraph(G)
    if g.ecount() == 0:
        return {"Q": 0.0, "n_communities": G.number_of_nodes(), "largest_share": 0.0,
                "median_size": 1.0}
    cl = louvain(g, seed)
    sizes = np.asarray(cl.sizes())
    return {
        "Q": float(cl.modularity),
        "n_communities": len(sizes),
        "largest_share": float(sizes.max() / g.vcount()),
        "median_size": float(np.median(sizes)),
    }


def community_verdict(c: dict[str, Any], z_Q: float, z_thr: float = 2.0,
                      q_min: float = 0.3) -> str:
    """accepted: Q значуще вища за нуль-модель і Q ≥ q_min; inconclusive: вища, але Q < q_min."""
    if not z_Q > z_thr:
        return "rejected"
    return "accepted" if c["Q"] >= q_min else "inconclusive"


def core_structure(G: nx.Graph) -> dict[str, Any]:
    """k_max, середнє ядрове число, частка вузлів у найглибшому ядрі."""
    g = to_igraph(G)
    if g.vcount() == 0:
        return {"k_max": 0, "core_mean": 0.0, "top_core_share": 0.0}
    core = np.asarray(g.coreness())
    k_max = int(core.max())
    return {"k_max": k_max, "core_mean": float(core.mean()),
            "top_core_share": float(np.mean(core == k_max))}


def core_verdict(z_kmax: float, z_thr: float = 2.0) -> str:
    """accepted: найглибше ядро значуще глибше, ніж у нуль-моделі з тими самими степенями."""
    return "accepted" if z_kmax > z_thr else "rejected"


def bfs_growth_series(
    G: nx.Graph, n_points: int = 12, seed: int = 0, start_frac: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Вкладені індуковані підграфи: префікси порядку BFS від випадкового вузла.

    Повертає (n_t, m_t) у n_points точках, рівномірних за log n від start_frac·n до n.
    Це наближення еволюції графа, коли часових міток немає; для цитатних мереж
    з датами краще брати справжні часові зрізи.
    """
    csr = to_csr(G)
    n = csr.n
    if n < 2:
        return np.zeros(0), np.zeros(0)
    rng = np.random.default_rng(seed)
    order = np.full(n, -1, dtype=np.int64)
    rank = np.full(n, -1, dtype=np.int64)
    pos = 0
    for s in rng.permutation(n):          # BFS по всіх компонентах, починаючи з випадкової
        if rank[s] >= 0:
            continue
        rank[s] = pos
        order[pos] = s
        head, pos = pos, pos + 1
        while head < pos:
            x = order[head]
            head += 1
            for y in csr.neighbors(x):
                if rank[y] < 0:
                    rank[y] = pos
                    order[pos] = y
                    pos += 1
    # Ребро з'являється, коли додано пізніший із двох кінців
    src = np.repeat(np.arange(n), csr.degrees)
    later = np.maximum(rank[src], rank[csr.indices])
    m_at = np.cumsum(np.bincount(later, minlength=n)) // 2      # кожне ребро двічі
    sizes = np.unique(np.geomspace(max(2, int(start_frac * n)), n, n_points).astype(np.int64))
    return sizes.astype(np.float64), m_at[sizes - 1].astype(np.float64)


def temporal_growth_series(
    G: nx.Graph, node_time: Mapping[Hashable, float], n_points: int = 12,
    start_frac: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Часові зрізи (Leskovec et al., 2007): у зріз t входять вузли з часом ≤ t і ребра між ними.

    Вузли без часу відкидаються. Точки — квантилі часу від start_frac до 1.
    """
    csr = to_csr(G)
    t = np.array([node_time.get(v, np.nan) for v in csr.nodes], dtype=np.float64)
    known = np.isfinite(t)
    if known.sum() < 2:
        return np.zeros(0), np.zeros(0)
    src = np.repeat(np.arange(csr.n), csr.degrees)
    half = src < csr.indices
    ok = half & known[src] & known[csr.indices]
    edge_t = np.maximum(t[src[ok]], t[csr.indices[ok]])
    node_t = np.sort(t[known])
    edge_t.sort()
    cuts = np.unique(np.quantile(node_t, np.linspace(start_frac, 1.0, n_points)))
    ns = np.searchsorted(node_t, cuts, side="right").astype(np.float64)
    ms = np.searchsorted(edge_t, cuts, side="right").astype(np.float64)
    return ns, ms


def densification(
    G: nx.Graph, n_starts: int = 5, n_points: int = 12, seed: int = 0,
    node_time: Mapping[Hashable, float] | None = None,
) -> dict[str, Any]:
    """Показник ущільнення a (m ~ n^a).

    З node_time — за часовими зрізами (method="temporal"); інакше — за вкладеними
    BFS-префіксами з n_starts стартів (method="bfs", наближення: BFS бере хаби рано,
    тож a зміщене донизу).
    """
    if node_time is not None:
        x, y = temporal_growth_series(G, node_time, n_points)
        keep = (x > 0) & (y > 0)
        fit = weighted_loglog_fit(x[keep], y[keep], np.ones(int(keep.sum())))
        return {"a": fit["slope"], "a_ci": (fit["ci_low"], fit["ci_high"]), "r2": fit["r2"],
                "method": "temporal"}
    ns, ms = [], []
    for i in range(n_starts):
        x, y = bfs_growth_series(G, n_points, seed + i)
        keep = y > 0
        ns.append(x[keep])
        ms.append(y[keep])
    if not ns or sum(len(x) for x in ns) < 3:
        nan = float("nan")
        return {"a": nan, "a_ci": (nan, nan), "r2": nan, "method": "bfs"}
    x, y = np.concatenate(ns), np.concatenate(ms)
    fit = weighted_loglog_fit(x, y, np.ones_like(x))
    return {"a": fit["slope"], "a_ci": (fit["ci_low"], fit["ci_high"]), "r2": fit["r2"],
            "method": "bfs"}


def densification_verdict(d: dict[str, Any]) -> str:
    lo, hi = d["a_ci"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "inconclusive"
    if lo > 1.0:
        return "accepted"
    return "rejected" if hi < 1.0 else "inconclusive"
