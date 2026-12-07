"""Нульові моделі для перевірки закономірностей.

- erdos_renyi — G(n, m) з тими самими n і m (база для малосвітовості);
- configuration — «стерта» конфігураційна модель: випадкове з'єднання півребер за
  послідовністю степенів G, петлі й кратні ребра відкидаються (степені зберігаються
  наближено);
- edge_swap — перестановка ребер Маслова–Снеппена: подвійні обміни кінців ребер,
  степені всіх вузлів зберігаються точно.

Усі моделі мають сигнатуру (G, seed) -> nx.Graph; configuration і edge_swap зберігають
ID вузлів G. null_zscores рахує z-оцінки статистик G відносно ансамблю нульової моделі.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable

import networkx as nx
import numpy as np
from numba import njit, types
from numba.typed import Dict

from pps._csr import to_csr

NullModel = Callable[[nx.Graph, int], nx.Graph]


def edge_arrays(G: nx.Graph) -> tuple[list[Hashable], np.ndarray, np.ndarray]:
    """Вузли G і кінці ребер (u < v) як позиції у списку вузлів."""
    csr = to_csr(G)
    src = np.repeat(np.arange(csr.n, dtype=np.int64), csr.degrees)
    mask = src < csr.indices
    return csr.nodes, src[mask], csr.indices[mask].copy()


def _from_arrays(nodes: list[Hashable], u: np.ndarray, v: np.ndarray) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(nodes)
    g.add_edges_from(zip([nodes[i] for i in u], [nodes[j] for j in v]))
    return g


def _unique_simple(u: np.ndarray, v: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Відкидає петлі й кратні ребра; повертає пари (min, max)."""
    a, b = np.minimum(u, v), np.maximum(u, v)
    keep = a != b
    codes = np.unique(a[keep] * n + b[keep])
    return codes // n, codes % n


def erdos_renyi(G: nx.Graph, seed: int) -> nx.Graph:
    """G(n, m): рівно m різних ребер, вибраних рівноймовірно (вузли 0..n−1)."""
    n, m = G.number_of_nodes(), G.number_of_edges()
    return erdos_renyi_nm(n, m, seed)


def erdos_renyi_nm(n: int, m: int, seed: int) -> nx.Graph:
    if m > n * (n - 1) // 2:
        raise ValueError("m перевищує кількість пар вузлів")
    rng = np.random.default_rng(seed)
    codes = np.zeros(0, dtype=np.int64)
    while len(codes) < m:
        k = int(1.2 * (m - len(codes))) + 16
        u, v = rng.integers(0, n, size=k), rng.integers(0, n, size=k)
        a, b = _unique_simple(u, v, n)
        codes = np.union1d(codes, a * n + b)
    codes = rng.permutation(codes)[:m]
    return _from_arrays(list(range(n)), codes // n, codes % n)


def configuration(G: nx.Graph, seed: int) -> nx.Graph:
    """Стерта конфігураційна модель зі збереженням ID вузлів."""
    nodes, u, v = edge_arrays(G)
    stubs = np.concatenate((u, v))
    rng = np.random.default_rng(seed)
    rng.shuffle(stubs)
    half = len(stubs) // 2
    a, b = _unique_simple(stubs[:half], stubs[half : 2 * half], max(len(nodes), 1))
    return _from_arrays(nodes, a, b)


@njit(cache=True)
def _double_edge_swap(
    u: np.ndarray, v: np.ndarray, n: int, n_attempts: int, seed: int
) -> int:  # pragma: no cover - компілюється numba
    np.random.seed(seed)
    m = len(u)
    # typed.Dict, а не set: numba-set зациклюється при частих add/discard (тестовано 0.68)
    present = Dict.empty(key_type=types.int64, value_type=types.boolean)
    for i in range(m):
        present[min(u[i], v[i]) * n + max(u[i], v[i])] = True
    done = 0
    for _ in range(n_attempts):
        i = np.random.randint(m)
        j = np.random.randint(m)
        if i == j:
            continue
        a, b = u[i], v[i]
        c, d = u[j], v[j]
        if np.random.random() < 0.5:
            c, d = d, c
        # (a, b), (c, d) -> (a, d), (c, b)
        if a == d or c == b:
            continue
        k1 = min(a, d) * n + max(a, d)
        k2 = min(c, b) * n + max(c, b)
        if k1 == k2 or k1 in present or k2 in present:
            continue
        del present[min(a, b) * n + max(a, b)]
        del present[min(c, d) * n + max(c, d)]
        present[k1] = True
        present[k2] = True
        u[i], v[i] = a, d
        u[j], v[j] = c, b
        done += 1
    return done


def edge_swap(G: nx.Graph, seed: int, swaps_per_edge: float = 10.0) -> nx.Graph:
    """Перестановка ребер Маслова–Снеппена (степені зберігаються точно)."""
    nodes, u, v = edge_arrays(G)
    if len(u) < 2:
        return G.copy()
    n_attempts = int(swaps_per_edge * len(u))
    _double_edge_swap(u, v, len(nodes), n_attempts, seed % (2**32))
    return _from_arrays(nodes, u, v)


NULL_MODELS: dict[str, NullModel] = {
    "erdos_renyi": erdos_renyi,
    "configuration": configuration,
    "edge_swap": edge_swap,
}


def null_ensemble_stats(
    G: nx.Graph,
    stats: Callable[[nx.Graph, int], dict[str, float]],
    model: str = "edge_swap",
    n_samples: int = 20,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Значення статистик на n_samples реалізаціях нульової моделі (seed + i)."""
    if model not in NULL_MODELS:
        raise ValueError(f"Невідома нульова модель {model!r}; доступні: {sorted(NULL_MODELS)}")
    gen = NULL_MODELS[model]
    acc: dict[str, list[float]] = {}
    for i in range(n_samples):
        for k, val in stats(gen(G, seed + i), seed + i).items():
            acc.setdefault(k, []).append(val)
    return {k: np.asarray(vals, dtype=np.float64) for k, vals in acc.items()}


def zscores(
    observed: dict[str, float], null: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """z = (x − середнє нуля) / ст. відхилення нуля; при нульовому розкиді z = ±inf або 0."""
    out: dict[str, dict[str, float]] = {}
    for k, x in observed.items():
        vals = null.get(k)
        if vals is None or len(vals) == 0:
            continue
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if sd > 0:
            z = (x - mu) / sd
        else:
            z = 0.0 if np.isclose(x, mu) else float(np.sign(x - mu) * np.inf)
        out[k] = {"observed": float(x), "null_mean": mu, "null_std": sd, "z": float(z)}
    return out


def null_zscores(
    G: nx.Graph,
    stats: Callable[[nx.Graph, int], dict[str, float]],
    model: str = "edge_swap",
    n_samples: int = 20,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """z-оцінки статистик G відносно ансамблю нульової моделі."""
    return zscores(stats(G, seed), null_ensemble_stats(G, stats, model, n_samples, seed))
