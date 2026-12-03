"""Перетворення графа networkx у CSR-масиви (спільне для метрик і семплерів)."""
from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import networkx as nx
import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class CSRGraph:
    """Неорієнтований граф у формі CSR; індекс i відповідає вузлу nodes[i]."""

    nodes: list[Hashable]
    indptr: np.ndarray
    indices: np.ndarray

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def degrees(self) -> np.ndarray:
        return np.diff(self.indptr)

    def neighbors(self, i: int) -> np.ndarray:
        return self.indices[self.indptr[i] : self.indptr[i + 1]]

    def matrix(self) -> sp.csr_array:
        data = np.ones(len(self.indices), dtype=np.float64)
        return sp.csr_array((data, self.indices, self.indptr), shape=(self.n, self.n))


def to_csr(G: nx.Graph) -> CSRGraph:
    """Будує CSR-подання; порядок вузлів — порядок G.nodes()."""
    nodes = list(G.nodes())
    if not nodes:
        return CSRGraph(nodes, np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64))
    a = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", weight=None)
    a.sort_indices()
    return CSRGraph(nodes, a.indptr.astype(np.int64), a.indices.astype(np.int64))
