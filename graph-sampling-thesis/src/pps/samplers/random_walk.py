"""Обхідні методи: Random Walk з поверненням (RW) і Metropolis–Hastings RW (MHRW).

Вибірка — індукований підграф на відвіданих вузлах. Якщо за `stall_steps` кроків
не знайдено нового вузла, обхід перезапускається з випадкового невідвіданого вузла.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from pps._csr import to_csr
from pps.samplers._common import InducedGrower, UniformStream, edge_budget


def random_walk(
    G: nx.Graph,
    rho: float,
    seed: int,
    *,
    restart_prob: float = 0.15,
    stall_steps: int = 1000,
) -> nx.Graph:
    """RW з поверненням у стартовий вузол з імовірністю restart_prob (Leskovec, Faloutsos 2006)."""
    target = edge_budget(G.number_of_edges(), rho)
    if target == 0:
        return nx.Graph()
    rng = np.random.default_rng(seed)
    csr = to_csr(G)
    deg = csr.degrees
    u01 = UniformStream(rng)
    grower = InducedGrower(csr, target)

    start = int(rng.integers(csr.n))
    cur, stall = start, 0
    grower.add(cur)
    while not grower.done:
        if stall >= stall_steps or deg[cur] == 0:
            start = grower.random_unvisited(rng)
            cur, stall = start, 0
            grower.add(cur)
            continue
        if u01.next() < restart_prob:
            cur = start
        else:
            cur = int(csr.indices[csr.indptr[cur] + int(u01.next() * deg[cur])])
        stall = 0 if grower.add(cur) else stall + 1
    return grower.subgraph(G)


def mhrw(G: nx.Graph, rho: float, seed: int, *, stall_steps: int = 1000) -> nx.Graph:
    """Metropolis–Hastings RW: перехід u→v приймається з імовірністю min(1, d_u/d_v).

    Стаціонарний розподіл рівномірний за вузлами (Gjoka et al., 2010).
    """
    target = edge_budget(G.number_of_edges(), rho)
    if target == 0:
        return nx.Graph()
    rng = np.random.default_rng(seed)
    csr = to_csr(G)
    deg = csr.degrees
    u01 = UniformStream(rng)
    grower = InducedGrower(csr, target)

    cur, stall = int(rng.integers(csr.n)), 0
    grower.add(cur)
    while not grower.done:
        if stall >= stall_steps or deg[cur] == 0:
            cur, stall = grower.random_unvisited(rng), 0
            grower.add(cur)
            continue
        nxt = int(csr.indices[csr.indptr[cur] + int(u01.next() * deg[cur])])
        if u01.next() < deg[cur] / deg[nxt]:
            cur = nxt
        stall = 0 if grower.add(cur) else stall + 1
    return grower.subgraph(G)
