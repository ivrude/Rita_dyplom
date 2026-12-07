"""Швидкі структурні статистики графа (через igraph) для паспорта й нульових моделей."""
from __future__ import annotations

import random

import igraph as ig
import networkx as nx
import numpy as np
from scipy.sparse import csgraph

from pps._csr import to_csr
from pps.patterns.nulls import edge_arrays


def to_igraph(G: nx.Graph) -> ig.Graph:
    """igraph-копія G; вершина i відповідає i-му вузлу G.nodes()."""
    nodes, u, v = edge_arrays(G)
    return ig.Graph(n=len(nodes), edges=np.column_stack((u, v)).tolist(), directed=False)


def louvain(g: ig.Graph, seed: int = 0) -> ig.VertexClustering:
    """Лувен (igraph multilevel) з відтворюваним seed; глобальний ГВЧ igraph відновлюється."""
    ig.set_random_number_generator(random.Random(seed))
    try:
        return g.community_multilevel()
    finally:
        ig.set_random_number_generator(random)


def modularity(G: nx.Graph, seed: int = 0) -> float:
    g = to_igraph(G)
    return float(louvain(g, seed).modularity) if g.ecount() else 0.0


def mean_path_length(G: nx.Graph, n_sources: int = 200, seed: int = 0) -> float:
    """Середня довжина найкоротшого шляху в найбільшій компоненті (BFS з n_sources джерел)."""
    csr = to_csr(G)
    if csr.n < 2 or len(csr.indices) == 0:
        return 0.0
    a = csr.matrix()
    _, labels = csgraph.connected_components(a, directed=False)
    giant = np.flatnonzero(labels == np.bincount(labels).argmax())
    rng = np.random.default_rng(seed)
    k = min(n_sources, len(giant))
    sources = rng.choice(giant, size=k, replace=False)
    total, count = 0.0, 0
    for start in range(0, k, 64):
        d = csgraph.shortest_path(a, method="D", unweighted=True, directed=False,
                                  indices=sources[start : start + 64])
        d = d[np.isfinite(d) & (d > 0)]
        total += float(d.sum())
        count += d.size
    return total / count if count else 0.0


def basic_stats(G: nx.Graph, seed: int = 0) -> dict[str, float]:
    """Статистики для z-оцінок відносно нульових моделей (E10).

    C — транзитивність; C_avg — середня локальна кластеризація (вузли зі степенем < 2
    дають 0); r — асортативність за степенем; Q — модулярність Лувена; k_max — найбільше
    ядрове число.
    """
    g = to_igraph(G)
    if g.ecount() == 0:
        return {"C": 0.0, "C_avg": 0.0, "r": float("nan"), "Q": 0.0, "k_max": 0.0}
    return {
        "C": float(g.transitivity_undirected()),
        "C_avg": float(g.transitivity_avglocal_undirected(mode="zero")),
        "r": float(g.assortativity_degree(directed=False)),
        "Q": float(louvain(g, seed).modularity),
        "k_max": float(max(g.coreness())),
    }
