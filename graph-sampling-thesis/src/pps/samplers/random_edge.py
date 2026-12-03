"""Random Edge (RE): рівномірна вибірка ρ·m ребер без повторень."""
from __future__ import annotations

import networkx as nx
import numpy as np

from pps.samplers._common import edge_budget


def random_edge(G: nx.Graph, rho: float, seed: int) -> nx.Graph:
    """Вибірка складається рівно з round(ρ·m) ребер та їхніх кінців."""
    target = edge_budget(G.number_of_edges(), rho)
    if target == 0:
        return nx.Graph()
    rng = np.random.default_rng(seed)
    edges = list(G.edges())
    idx = rng.choice(len(edges), size=target, replace=False)
    S = nx.Graph()
    S.add_edges_from(edges[i] for i in np.sort(idx))
    return S
