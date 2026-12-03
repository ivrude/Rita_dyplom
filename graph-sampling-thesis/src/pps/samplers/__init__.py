"""Методи семплінгу: базові та PPS. Єдиний інтерфейс: sample(G, rho, seed) -> Graph.

Бюджет для всіх методів — за ребрами: |E_S| ≈ ρ·m. ID вузлів не перенумеровуються.
"""
from __future__ import annotations

from collections.abc import Callable

import networkx as nx

from pps.samplers.forest_fire import forest_fire
from pps.samplers.random_edge import random_edge
from pps.samplers.random_node import random_node
from pps.samplers.random_walk import mhrw, random_walk

Sampler = Callable[[nx.Graph, float, int], nx.Graph]

SAMPLERS: dict[str, Sampler] = {
    "random_node": random_node,
    "random_edge": random_edge,
    "random_walk": random_walk,
    "mhrw": mhrw,
    "forest_fire": forest_fire,
}


def get_sampler(name: str) -> Sampler:
    try:
        return SAMPLERS[name]
    except KeyError:
        raise ValueError(f"Невідомий семплер {name!r}; доступні: {sorted(SAMPLERS)}") from None


__all__ = [
    "SAMPLERS",
    "Sampler",
    "forest_fire",
    "get_sampler",
    "mhrw",
    "random_edge",
    "random_node",
    "random_walk",
]
