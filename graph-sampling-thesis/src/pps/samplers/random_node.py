"""Random Node (RN): індукований підграф на рівномірно випадкових вузлах."""
from __future__ import annotations

import networkx as nx
import numpy as np

from pps._csr import to_csr
from pps.samplers._common import InducedGrower, edge_budget


def random_node(G: nx.Graph, rho: float, seed: int) -> nx.Graph:
    """Додає вузли у випадковому порядку, доки |E_S| ≥ ρ·m."""
    target = edge_budget(G.number_of_edges(), rho)
    if target == 0:
        return nx.Graph()
    rng = np.random.default_rng(seed)
    csr = to_csr(G)
    grower = InducedGrower(csr, target)
    for i in rng.permutation(csr.n):
        grower.add(int(i))
        if grower.done:
            break
    return grower.subgraph(G)
