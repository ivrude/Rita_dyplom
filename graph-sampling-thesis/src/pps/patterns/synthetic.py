"""Синтетичний корпус для E11: графи з відомим механізмом утворення.

Класи: er (Ердеш–Реньї G(n, m)), ba (Барабаші–Альберт), hk (Holme–Kim: BA + тріадне
замикання — той самий розподіл степенів, що й ba, але висока кластеризація), ws
(Ваттс–Строгац), lfr (LFR — спільноти + степеневі степені). Параметри кожного графа
випадкові в заданих межах; середній степінь k̄ спільний для всіх класів, щоб класи не
розрізнялися тривіально за щільністю. Усі графи — найбільша компонента, без петель.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np

CLASSES: tuple[str, ...] = ("er", "ba", "hk", "ws", "lfr")
K_RANGE = (6, 16)          # середній степінь


@dataclass(frozen=True)
class SyntheticGraph:
    name: str
    cls: str
    n: int
    params: dict[str, float]
    seed: int


def _clean(g: nx.Graph) -> nx.Graph:
    g = nx.Graph(g)
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    for v in g:
        g.nodes[v].clear()
    if g.number_of_nodes():
        g = g.subgraph(max(nx.connected_components(g), key=len)).copy()
    return nx.convert_node_labels_to_integers(g)


def _er(n: int, k: float, rng: np.random.Generator, seed: int) -> tuple[nx.Graph, dict]:
    return nx.gnm_random_graph(n, round(n * k / 2), seed=seed), {}


def _ba(n: int, k: float, rng: np.random.Generator, seed: int) -> tuple[nx.Graph, dict]:
    m = max(1, round(k / 2))
    return nx.barabasi_albert_graph(n, m, seed=seed), {"m": m}


def _hk(n: int, k: float, rng: np.random.Generator, seed: int) -> tuple[nx.Graph, dict]:
    m = max(1, round(k / 2))
    p = float(rng.uniform(0.3, 0.9))
    return nx.powerlaw_cluster_graph(n, m, p, seed=seed), {"m": m, "p": p}


def _ws(n: int, k: float, rng: np.random.Generator, seed: int) -> tuple[nx.Graph, dict]:
    kk = max(2, 2 * round(k / 2))
    p = float(rng.uniform(0.01, 0.3))
    return nx.connected_watts_strogatz_graph(n, kk, p, seed=seed), {"k": kk, "p": p}


def _lfr(n: int, k: float, rng: np.random.Generator, seed: int) -> tuple[nx.Graph, dict]:
    tau1 = float(rng.uniform(2.2, 3.0))
    mu = float(rng.uniform(0.05, 0.4))
    for attempt in range(20):            # генератор LFR іноді не збігається — інший seed
        try:
            g = nx.LFR_benchmark_graph(
                n, tau1, 1.5, mu, average_degree=k, max_degree=int(3 * np.sqrt(n)),
                min_community=20, max_community=max(40, n // 10), seed=seed + attempt,
                max_iters=500,
            )
            return g, {"tau1": tau1, "mu": mu}
        except nx.ExceededMaxIterations:
            continue
    raise RuntimeError(f"LFR не згенеровано: n={n}, k={k}, tau1={tau1}, mu={mu}")


GENERATORS: dict[str, Callable[..., tuple[nx.Graph, dict[str, Any]]]] = {
    "er": _er, "ba": _ba, "hk": _hk, "ws": _ws, "lfr": _lfr,
}


def synthetic_specs(
    per_class: int, sizes: tuple[int, ...] = (1000, 2000, 5000), seed: int = 0,
    classes: tuple[str, ...] = CLASSES,
) -> list[SyntheticGraph]:
    """Опис корпусу: per_class графів кожного класу для кожного розміру."""
    rng = np.random.default_rng(seed)
    specs = []
    for cls in classes:
        if cls not in GENERATORS:
            raise ValueError(f"Невідомий клас {cls!r}; доступні: {sorted(GENERATORS)}")
        for n in sizes:
            for i in range(per_class):
                k = float(rng.uniform(*K_RANGE))
                s = int(rng.integers(0, 2**31 - 1))
                specs.append(SyntheticGraph(f"{cls}-n{n}-{i}", cls, n, {"k": k}, s))
    return specs


def generate(spec: SyntheticGraph) -> tuple[nx.Graph, dict[str, float]]:
    """Граф за описом; повертає також усі фактичні параметри генератора."""
    rng = np.random.default_rng(spec.seed)
    g, extra = GENERATORS[spec.cls](spec.n, spec.params["k"], rng, spec.seed)
    return _clean(g), {**spec.params, **extra}


def iter_corpus(specs: list[SyntheticGraph]) -> Iterator[tuple[SyntheticGraph, nx.Graph]]:
    for s in specs:
        yield s, generate(s)[0]
