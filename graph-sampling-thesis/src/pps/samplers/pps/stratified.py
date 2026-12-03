"""Етап 2 PPS: стратифікований семплінг під бюджет ребер.

Пропорційний розподіл: кожна страта h отримує частку вибірки N_h / N. Вузли додаються
по одному; черговою береться страта з найменшим «часом наступної появи»
(k + u_h) · N / N_h, u_h ~ U(0, 1). Тож після t кроків |t_h − t·N_h/N| ≤ 1
незалежно від того, на якому кроці вичерпається бюджет ребер.

Режими вибору вузла всередині страти:
- "proportional" — рівномірно серед невибраних вузлів страти;
- "connected" — з імовірністю p_local серед сусідів уже вибраних вузлів (фронту),
  інакше рівномірно; вибірка лишається зв'язнішою (як в обхідних методах).
  Вузол фронту обирається турніром: з `tournament` випадкових кандидатів береться той,
  що має найбільше сусідів у S (tournament=1 — рівномірно). Більший турнір дає
  щільнішу вибірку: менше вузлів на той самий бюджет ребер.
"""
from __future__ import annotations

import heapq

import numpy as np

from pps.samplers._common import IndexedSet, InducedGrower, UniformStream
from pps.samplers.pps.profiling import GraphProfile

MODES = ("proportional", "connected")


def stratified_sample(
    gp: GraphProfile,
    target_edges: int,
    rng: np.random.Generator,
    mode: str = "connected",
    p_local: float = 1.0,
    tournament: int = 1,
) -> InducedGrower:
    if mode not in MODES:
        raise ValueError(f"mode має бути одним із {MODES}, отримано {mode!r}")
    if tournament < 1:
        raise ValueError("tournament має бути ≥ 1")
    csr, strata = gp.csr, gp.strata
    n = csr.n
    sizes = gp.stratum_sizes
    unvisited = [IndexedSet() for _ in range(gp.n_strata)]
    for i in rng.permutation(n):
        unvisited[strata[i]].add(int(i))
    frontier = [IndexedSet() for _ in range(gp.n_strata)]
    in_frontier = np.zeros(n, dtype=bool)
    cnt = np.zeros(n, dtype=np.int64)          # кількість сусідів у S
    u01 = UniformStream(rng)
    grower = InducedGrower(csr, target_edges)

    period = n / sizes
    offsets = rng.random(gp.n_strata)
    heap = [(offsets[h] * period[h], h) for h in range(gp.n_strata) if sizes[h] > 0]
    heapq.heapify(heap)

    while not grower.done and heap:
        due, h = heapq.heappop(heap)
        if mode == "connected" and len(frontier[h]) and u01.next() < p_local:
            v = frontier[h].choice(u01.next())
            for _ in range(tournament - 1):
                c = frontier[h].choice(u01.next())
                if cnt[c] > cnt[v]:
                    v = c
        else:
            v = unvisited[h].choice(u01.next())
        unvisited[h].discard(v)
        if in_frontier[v]:
            frontier[h].discard(v)
            in_frontier[v] = False
        grower.add(v)
        if mode == "connected":
            nbrs = csr.neighbors(v)
            cnt[nbrs] += 1
            new = nbrs[~grower.visited[nbrs] & ~in_frontier[nbrs]]
            in_frontier[new] = True
            for w in new.tolist():
                frontier[strata[w]].add(w)
        if len(unvisited[h]):
            heapq.heappush(heap, (due + period[h], h))
    return grower
