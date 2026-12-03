"""Профілювання графа: обчислення структурних властивостей P_k(G)."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph

from pps._csr import to_csr

PROPERTIES: tuple[str, ...] = (
    "degree",
    "clustering",
    "eff_diameter",
    "communities",
    "kcore",
    "pagerank",
)

Profile = dict[str, Any]


def degree_sequence(G: nx.Graph) -> np.ndarray:
    return np.fromiter((d for _, d in G.degree()), dtype=np.int64, count=G.number_of_nodes())


def clustering_from_adjacency(a: sp.sparray) -> np.ndarray:
    """Локальна кластеризація за симетричною 0/1-матрицею суміжності (A²∘A)."""
    n = a.shape[0]
    if n == 0:
        return np.zeros(0)
    tri = np.asarray((a @ a).multiply(a).sum(axis=1)).ravel() / 2.0
    deg = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    denom = deg * (deg - 1.0)
    out = np.zeros(n)
    mask = denom > 0
    out[mask] = 2.0 * tri[mask] / denom[mask]
    return out


def local_clustering(G: nx.Graph) -> np.ndarray:
    """Локальні коефіцієнти кластеризації (через розріджене A²∘A — швидше за nx.clustering)."""
    csr = to_csr(G)
    if csr.n == 0:
        return np.zeros(0)
    return clustering_from_adjacency(csr.matrix())


def effective_diameter(
    G: nx.Graph, seed: int = 0, n_sources: int = 500, q: float = 0.9, chunk: int = 64
) -> float:
    """q-квантиль відстаней між досяжними парами (оцінка BFS з n_sources випадкових джерел)."""
    csr = to_csr(G)
    if csr.n < 2 or len(csr.indices) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    k = min(n_sources, csr.n)
    sources = rng.choice(csr.n, size=k, replace=False) if k < csr.n else np.arange(csr.n)
    a = csr.matrix()
    counts = np.zeros(1, dtype=np.int64)
    for start in range(0, len(sources), chunk):
        dist = csgraph.shortest_path(
            a, method="D", unweighted=True, directed=False, indices=sources[start : start + chunk]
        )
        finite = dist[np.isfinite(dist) & (dist > 0)].astype(np.int64)
        c = np.bincount(finite)
        if len(c) > len(counts):
            counts = np.pad(counts, (0, len(c) - len(counts)))
        counts[: len(c)] += c
    total = counts.sum()
    if total == 0:
        return 0.0
    # Лінійна інтерполяція кумулятивного розподілу відстаней (як у Leskovec et al.)
    cdf = np.cumsum(counts) / total
    hops = np.arange(len(counts), dtype=np.float64)
    return float(np.interp(q, cdf, hops))


def community_labels(G: nx.Graph, seed: int = 0) -> dict[Any, int]:
    """Розбиття Лувена: вузол -> номер спільноти."""
    if G.number_of_nodes() == 0:
        return {}
    comms = nx.community.louvain_communities(G, seed=seed)
    return {v: i for i, c in enumerate(comms) for v in c}


def core_numbers(G: nx.Graph) -> np.ndarray:
    if G.number_of_nodes() == 0:
        return np.zeros(0, dtype=np.int64)
    return np.fromiter(nx.core_number(G).values(), dtype=np.int64, count=G.number_of_nodes())


def pagerank(G: nx.Graph) -> dict[Any, float]:
    if G.number_of_nodes() == 0:
        return {}
    return nx.pagerank(G)


def profile(
    G: nx.Graph,
    properties: Iterable[str] | None = None,
    seed: int = 0,
    n_sources: int = 500,
) -> Profile:
    """Обчислює профіль графа: словник властивість -> значення.

    degree, clustering, kcore — масиви по вузлах (розподіли);
    eff_diameter — число; communities, pagerank — словники за ID вузлів.
    """
    props = tuple(properties) if properties is not None else PROPERTIES
    unknown = set(props) - set(PROPERTIES)
    if unknown:
        raise ValueError(f"Невідомі властивості: {sorted(unknown)}")
    out: Profile = {}
    for p in props:
        if p == "degree":
            out[p] = degree_sequence(G)
        elif p == "clustering":
            out[p] = local_clustering(G)
        elif p == "eff_diameter":
            out[p] = effective_diameter(G, seed=seed, n_sources=n_sources)
        elif p == "communities":
            out[p] = community_labels(G, seed=seed)
        elif p == "kcore":
            out[p] = core_numbers(G)
        elif p == "pagerank":
            out[p] = pagerank(G)
    return out
