"""Спільні засоби семплерів: перевірка ρ, бюджет за ребрами, нарощування підграфа.

Бюджет: |E_S| ≈ ρ·m для всіх методів. Вузлові та обхідні методи додають вузли
в порядку відвідування, доки індукований підграф не матиме ≥ ρ·m ребер
(перевищення — не більше за степінь останнього доданого вузла).
"""
from __future__ import annotations

from collections.abc import Hashable

import networkx as nx
import numpy as np

from pps._csr import CSRGraph


def check_rho(rho: float) -> None:
    if not 0.0 < rho <= 1.0:
        raise ValueError(f"rho має бути в (0, 1], отримано {rho}")


def edge_budget(m: int, rho: float) -> int:
    """Цільова кількість ребер вибірки: round(ρ·m), щонайменше 1 (якщо m > 0)."""
    check_rho(rho)
    if m == 0:
        return 0
    return min(m, max(1, round(rho * m)))


class InducedGrower:
    """Інкрементно рахує ребра індукованого підграфа під час додавання вузлів."""

    def __init__(self, csr: CSRGraph, target_edges: int) -> None:
        self.csr = csr
        self.target = target_edges
        self.visited = np.zeros(csr.n, dtype=bool)
        self.order: list[int] = []
        self.edges = 0

    @property
    def done(self) -> bool:
        return self.edges >= self.target

    def add(self, i: int) -> bool:
        """Додає вузол (індекс у CSR). Повертає True, якщо вузол новий."""
        if self.visited[i]:
            return False
        self.edges += int(self.visited[self.csr.neighbors(i)].sum())
        self.visited[i] = True
        self.order.append(i)
        return True

    def random_unvisited(self, rng: np.random.Generator) -> int:
        free = np.flatnonzero(~self.visited)
        return int(free[rng.integers(len(free))])

    def subgraph(self, G: nx.Graph) -> nx.Graph:
        nodes: list[Hashable] = [self.csr.nodes[i] for i in self.order]
        return G.subgraph(nodes).copy()


class IndexedSet:
    """Множина цілих з O(1) додаванням, вилученням і випадковим вибором."""

    def __init__(self) -> None:
        self.items: list[int] = []
        self.pos: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __contains__(self, x: int) -> bool:
        return x in self.pos

    def add(self, x: int) -> None:
        if x not in self.pos:
            self.pos[x] = len(self.items)
            self.items.append(x)

    def discard(self, x: int) -> None:
        i = self.pos.pop(x, None)
        if i is None:
            return
        last = self.items.pop()
        if i < len(self.items):
            self.items[i] = last
            self.pos[last] = i

    def choice(self, u: float) -> int:
        """Елемент за рівномірним u ∈ [0, 1)."""
        return self.items[int(u * len(self.items))]


class UniformStream:
    """Пакетна генерація U(0,1) — швидше, ніж rng.random() на кожному кроці обходу."""

    def __init__(self, rng: np.random.Generator, batch: int = 65536) -> None:
        self.rng = rng
        self.batch = batch
        self.buf = rng.random(batch)
        self.pos = 0

    def next(self) -> float:
        if self.pos == self.batch:
            self.buf = self.rng.random(self.batch)
            self.pos = 0
        u = self.buf[self.pos]
        self.pos += 1
        return float(u)
