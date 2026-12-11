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


def core_periphery_fit(g: ig.Graph) -> dict[str, float]:
    """Дискретна модель «ядро–периферія» Боргатті–Евереттa (Borgatti, Everett, 2000).

    Ідеальна матриця: пара вузлів з'єднана, якщо хоча б один кінець у ядрі (ядро — кліка,
    периферія з'єднана лише з ядром). Вузли впорядковано за (coreness, degree) спадно;
    для кожного розміру ядра c = 1..n−2 (ядро — перші c вузлів) рахується кореляція
    Пірсона між матрицею суміжності A та ідеальною A* за всіма N = n(n−1)/2 парами:
        Σ A·A* = кількість ребер із min(rank) < c,   |A*| = c(c−1)/2 + c(n−c),
        ρ(c) = (N·ΣAA* − m·|A*|) / √(m(N−m)·|A*|(N−|A*|)).
    Результат — максимум за c: cp_corr, cp_core_size, cp_core_frac. Складність O(n + m).
    Обмеження: ρ залежить від порядку вузлів (тут — евристичний, за ядровим числом),
    тож cp_corr — нижня оцінка максимуму за всіма розбиттями.
    """
    nan = float("nan")
    n, m = g.vcount(), g.ecount()
    if n < 3 or m == 0:
        return {"cp_corr": nan, "cp_core_size": nan, "cp_core_frac": nan}
    core = np.asarray(g.coreness(), dtype=np.int64)
    deg = np.asarray(g.degree(), dtype=np.int64)
    order = np.lexsort((np.arange(n), -deg, -core))     # спадно за coreness, потім degree
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    e = np.asarray(g.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    min_rank = np.minimum(rank[e[:, 0]], rank[e[:, 1]])
    c = np.arange(1, n - 1, dtype=np.float64)
    hits = np.cumsum(np.bincount(min_rank, minlength=n))[: n - 2].astype(np.float64)
    N = n * (n - 1) / 2.0
    s_ideal = c * (c - 1) / 2.0 + c * (n - c)
    mf = float(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (N * hits - mf * s_ideal) / np.sqrt(mf * (N - mf) * s_ideal * (N - s_ideal))
    rho = np.where(np.isfinite(rho), rho, -np.inf)
    best = int(np.argmax(rho))
    if not np.isfinite(rho[best]):
        return {"cp_corr": nan, "cp_core_size": nan, "cp_core_frac": nan}
    size = best + 1
    return {"cp_corr": float(rho[best]), "cp_core_size": float(size),
            "cp_core_frac": size / n}


def cp_stats(G: nx.Graph, seed: int = 0) -> dict[str, float]:
    """Лише cp_corr — для окремого нуль-ансамблю, якщо в готових z-оцінках його немає."""
    return {"cp_corr": core_periphery_fit(to_igraph(G))["cp_corr"]}


def basic_stats(G: nx.Graph, seed: int = 0) -> dict[str, float]:
    """Статистики для z-оцінок відносно нульових моделей (E10).

    C — транзитивність; C_avg — середня локальна кластеризація (вузли зі степенем < 2
    дають 0); r — асортативність за степенем; Q — модулярність Лувена; k_max — найбільше
    ядрове число (описове); cp_corr — кореляція з ідеальною моделлю «ядро–периферія»
    Боргатті–Евереттa (core_periphery_fit).
    """
    g = to_igraph(G)
    if g.ecount() == 0:
        return {"C": 0.0, "C_avg": 0.0, "r": float("nan"), "Q": 0.0, "k_max": 0.0,
                "cp_corr": float("nan")}
    return {
        "C": float(g.transitivity_undirected()),
        "C_avg": float(g.transitivity_avglocal_undirected(mode="zero")),
        "r": float(g.assortativity_degree(directed=False)),
        "Q": float(louvain(g, seed).modularity),
        "k_max": float(max(g.coreness())),
        "cp_corr": core_periphery_fit(g)["cp_corr"],
    }
