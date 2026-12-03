"""Етап 1 PPS: профілювання графа та побудова страт «спільнота × інтервал степеня»."""
from __future__ import annotations

import weakref
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import scipy.sparse as sp

from pps._csr import CSRGraph, to_csr
from pps.metrics.properties import clustering_from_adjacency


@dataclass(frozen=True)
class GraphProfile:
    """Профіль G, потрібний PPS. Масиви індексовані позиціями вузлів у csr.nodes."""

    csr: CSRGraph
    adj: sp.csr_array
    degree: np.ndarray
    clustering: np.ndarray
    community: np.ndarray       # мітка спільноти; дрібні злито в одну «інші»
    degree_bin: np.ndarray
    strata: np.ndarray          # номер страти 0..n_strata-1
    n_strata: int
    m: int
    _kcore: dict[str, np.ndarray] = field(default_factory=dict, repr=False, compare=False)

    @property
    def kcore(self) -> np.ndarray:
        """Ядрові числа G (обчислюються ліниво — потрібні лише для корекції за kcore)."""
        if "v" not in self._kcore:
            g = nx.from_scipy_sparse_array(self.adj)
            core = nx.core_number(g)
            self._kcore["v"] = np.array([core[i] for i in range(self.csr.n)], dtype=np.int64)
        return self._kcore["v"]

    @property
    def stratum_sizes(self) -> np.ndarray:
        return np.bincount(self.strata, minlength=self.n_strata)


def degree_bins(deg: np.ndarray, n_bins: int) -> np.ndarray:
    """Логарифмічні інтервали: [0..1], [2..3], [4..7], ...; останній — відкритий."""
    if n_bins < 1:
        raise ValueError("n_bins має бути ≥ 1")
    b = np.floor(np.log2(np.maximum(deg, 1))).astype(np.int64)
    return np.minimum(b, n_bins - 1)


def community_partition(
    csr: CSRGraph, G: nx.Graph, min_size: int, seed: int
) -> np.ndarray:
    """Лувен на G; спільноти впорядковано за розміром, менші за min_size злито в одну."""
    index = {v: i for i, v in enumerate(csr.nodes)}
    comms = sorted(nx.community.louvain_communities(G, seed=seed), key=len, reverse=True)
    labels = np.empty(csr.n, dtype=np.int64)
    big = [c for c in comms if len(c) >= min_size]
    other = len(big)
    for k, c in enumerate(comms):
        lab = min(other, k)
        for v in c:
            labels[index[v]] = lab
    return labels


def build_profile(
    G: nx.Graph, n_deg_bins: int = 6, min_comm_size: int = 20, seed: int = 0
) -> GraphProfile:
    csr = to_csr(G)
    adj = csr.matrix()
    deg = csr.degrees
    comm = community_partition(csr, G, min_comm_size, seed)
    dbin = degree_bins(deg, n_deg_bins)
    _, strata = np.unique(comm * n_deg_bins + dbin, return_inverse=True)
    strata = strata.astype(np.int64)
    return GraphProfile(
        csr=csr,
        adj=adj,
        degree=deg,
        clustering=clustering_from_adjacency(adj),
        community=comm,
        degree_bin=dbin,
        strata=strata,
        n_strata=int(strata.max()) + 1 if len(strata) else 0,
        m=G.number_of_edges(),
    )


_CACHE: weakref.WeakKeyDictionary[nx.Graph, dict[tuple, GraphProfile]] = (
    weakref.WeakKeyDictionary()
)


def get_profile(
    G: nx.Graph, n_deg_bins: int = 6, min_comm_size: int = 20, seed: int = 0
) -> GraphProfile:
    """Профіль із кешем на об'єкт G (повторні запуски не перераховують Лувена).

    Якщо кількість вузлів чи ребер G змінилася, профіль перебудовується.
    """
    key = (n_deg_bins, min_comm_size, seed)
    per_graph = _CACHE.setdefault(G, {})
    gp = per_graph.get(key)
    if gp is None or gp.csr.n != G.number_of_nodes() or gp.m != G.number_of_edges():
        gp = build_profile(G, n_deg_bins, min_comm_size, seed)
        per_graph[key] = gp
    return gp
