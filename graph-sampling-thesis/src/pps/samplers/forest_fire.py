"""Forest Fire (FF) для неорієнтованого графа (Leskovec, Faloutsos 2006)."""
from __future__ import annotations

from collections import deque

import networkx as nx
import numpy as np

from pps._csr import to_csr
from pps.samplers._common import InducedGrower, edge_budget


def forest_fire(G: nx.Graph, rho: float, seed: int, *, p_forward: float = 0.7) -> nx.Graph:
    """Кожен підпалений вузол підпалює x ~ Geom невідвіданих сусідів, E[x] = p/(1−p).

    Коли вогонь згасає, він розпалюється з випадкового невідвіданого вузла.
    Вибірка — індукований підграф на підпалених вузлах.
    """
    if not 0.0 <= p_forward < 1.0:
        raise ValueError(f"p_forward має бути в [0, 1), отримано {p_forward}")
    target = edge_budget(G.number_of_edges(), rho)
    if target == 0:
        return nx.Graph()
    rng = np.random.default_rng(seed)
    csr = to_csr(G)
    grower = InducedGrower(csr, target)
    queue: deque[int] = deque()

    while not grower.done:
        if not queue:
            v = grower.random_unvisited(rng)
            grower.add(v)
            queue.append(v)
            continue
        cur = queue.popleft()
        nbrs = csr.neighbors(cur)
        free = nbrs[~grower.visited[nbrs]]
        if len(free) == 0:
            continue
        x = int(rng.geometric(1.0 - p_forward)) - 1   # носій {0, 1, 2, ...}
        if x == 0:
            continue
        for v in rng.permutation(free)[:x]:
            grower.add(int(v))
            queue.append(int(v))
            if grower.done:
                break
    return grower.subgraph(G)
