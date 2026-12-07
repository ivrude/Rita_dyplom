"""Методи семплінгу: базові та PPS. Єдиний інтерфейс: sample(G, rho, seed) -> Graph.

Бюджет для всіх методів — за ребрами: |E_S| ≈ ρ·m. ID вузлів не перенумеровуються.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import networkx as nx

from pps.samplers.forest_fire import forest_fire
from pps.samplers.pps import pps
from pps.samplers.pps.correction import PATTERN_PROPERTIES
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
    # PPS: повний метод і варіанти для абляції (режим етапу 2 × наявність етапу 3)
    "pps": pps,
    "pps_nocorr": partial(pps, correction=False),
    "pps_prop": partial(pps, mode="proportional"),
    "pps_prop_nocorr": partial(pps, mode="proportional", correction=False),
    "pps_degstrata": partial(pps, n_deg_bins=6),   # страти «спільнота × степінь» (з плану)
    "pps_t1": partial(pps, tournament=1),          # рівномірний вибір із фронту
    # H3: J на параметрах закономірностей (r, α) замість TV(страт)
    "pps_patterns": partial(pps, properties=PATTERN_PROPERTIES),
}

BASELINES: tuple[str, ...] = (
    "random_node", "random_edge", "random_walk", "mhrw", "forest_fire",
)


def get_sampler(name: str) -> Sampler:
    try:
        return SAMPLERS[name]
    except KeyError:
        raise ValueError(f"Невідомий семплер {name!r}; доступні: {sorted(SAMPLERS)}") from None


__all__ = [
    "BASELINES",
    "SAMPLERS",
    "Sampler",
    "forest_fire",
    "get_sampler",
    "mhrw",
    "pps",
    "random_edge",
    "random_node",
    "random_walk",
]
