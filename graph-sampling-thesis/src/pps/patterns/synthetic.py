"""Синтетичні графи з відомим механізмом утворення: E11 (CLASSES) і E14 (VALIDATION_CLASSES).

Класи: er (Ердеш–Реньї G(n, m)), ba (Барабаші–Альберт), hk (Holme–Kim: BA + тріадне
замикання — той самий розподіл степенів, що й ba, але висока кластеризація), ws
(Ваттс–Строгац), lfr (LFR — спільноти + степеневі степені). Параметри кожного графа
випадкові в заданих межах; середній степінь k̄ спільний для всіх класів, щоб класи не
розрізнялися тривіально за щільністю. Усі графи — найбільша компонента, без петель.

Для E14 (графи з відомими структурними властивостями, категорія даних «а»):
    cm_pl       — конфігураційна модель зі степенями з дискретного степеневого закону,
                  γ ∈ [2.3, 3.0], k_min за середнім степенем, відсікання √(n·k̄);
    cm_ln       — те саме з логнормальними степенями (важкий хвіст, але не степеневий закон);
    assort_pos, assort_neg — cm_pl, перемонтований парами ребер (Xulvi-Brunet, Sokolov,
                  2004) до r = ±0.25 (степені зберігаються);
    cp          — двоблокова SBM «ядро–периферія»: ядро 10 % вузлів, p_cc ∈ [0.25, 0.5],
                  p_cp ∈ [0.02, 0.05] (при n ≤ 2000; для n > 2000 — × 2000/n),
                  p_pp = u·p_cp, u ∈ [0, 0.05]. Периферія навмисно розріджена: якщо p_pp
                  задавати за середнім степенем, блоки стають асортативними й структура
                  повністю пояснюється степенями (Kojaku, Masuda, 2018) — це вже не
                  «ядро–периферія» відносно нуля зі збереженням степенів. k̄ цього класу
                  ≈ 12–30 (поза K_RANGE).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import igraph as ig
import networkx as nx
import numpy as np
from numba import njit, types
from numba.typed import Dict

from pps.patterns.powerlaw_fit import sample_power_law

CLASSES: tuple[str, ...] = ("er", "ba", "hk", "ws", "lfr")
VALIDATION_CLASSES: tuple[str, ...] = CLASSES + (
    "cm_pl", "cm_ln", "assort_pos", "assort_neg", "cp",
)
K_RANGE = (6, 16)          # середній степінь
R_TARGET = 0.25            # |r| для assort_pos / assort_neg
CP_CORE_FRAC = 0.10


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


def _stub_matching(deg: np.ndarray, rng: np.random.Generator) -> nx.Graph:
    """«Стерта» конфігураційна модель: випадкове парування півребер, петлі й кратні
    ребра відкидаються."""
    deg = deg.astype(np.int64).copy()
    if deg.sum() % 2:
        deg[int(rng.integers(len(deg)))] += 1
    stubs = np.repeat(np.arange(len(deg)), deg)
    rng.shuffle(stubs)
    a, b = stubs[0::2], stubs[1::2]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keep = lo != hi
    codes = np.unique(lo[keep] * len(deg) + hi[keep])
    g = nx.Graph()
    g.add_nodes_from(range(len(deg)))
    g.add_edges_from(zip((codes // len(deg)).tolist(), (codes % len(deg)).tolist()))
    return g


def _cutoff(n: int, k: float) -> int:
    return max(2, int(np.sqrt(n * k)))


def powerlaw_degrees(
    n: int, gamma: float, k_min: int, cutoff: int, rng: np.random.Generator
) -> np.ndarray:
    """n степенів із дискретного степеневого закону з k ≥ k_min, обрізаного на cutoff."""
    deg = sample_power_law(rng, gamma, k_min, n)
    bad = deg > cutoff
    while bad.any():                         # перевибір значень понад відсікання
        deg[bad] = sample_power_law(rng, gamma, k_min, int(bad.sum()))
        bad = deg > cutoff
    return deg


def _cm_pl_params(n: int, k: float, rng: np.random.Generator) -> tuple[float, int, int]:
    gamma = float(rng.uniform(2.3, 3.0))
    # Середнє дискретного степеневого закону ≈ k_min (γ−1)/(γ−2)
    k_min = max(1, round(k * (gamma - 2.0) / (gamma - 1.0)))
    return gamma, k_min, _cutoff(n, k)


def _cm_pl(n: int, k: float, rng: np.random.Generator, seed: int) -> tuple[nx.Graph, dict]:
    gamma, k_min, cut = _cm_pl_params(n, k, rng)
    g = _stub_matching(powerlaw_degrees(n, gamma, k_min, cut, rng), rng)
    return g, {"gamma": gamma, "k_min": k_min, "cutoff": cut}


def cm_pl_graph(n: int, gamma: float, k: float, seed: int) -> tuple[nx.Graph, dict]:
    """cm_pl із фіксованими γ і k̄ (для великих графів E15); найбільша компонента."""
    rng = np.random.default_rng(seed)
    k_min = max(1, round(k * (gamma - 2.0) / (gamma - 1.0)))
    cut = _cutoff(n, k)
    g = _clean(_stub_matching(powerlaw_degrees(n, gamma, k_min, cut, rng), rng))
    return g, {"gamma": gamma, "k_min": float(k_min), "cutoff": float(cut), "n_gen": float(n)}


def _cm_ln(n: int, k: float, rng: np.random.Generator, seed: int) -> tuple[nx.Graph, dict]:
    sigma = float(rng.uniform(0.8, 1.2))
    mu = float(np.log(k) - sigma**2 / 2.0)               # E[e^X] = k
    cut = _cutoff(n, k)
    deg = np.clip(np.round(rng.lognormal(mu, sigma, n)), 1, cut).astype(np.int64)
    return _stub_matching(deg, rng), {"ln_mu": mu, "ln_sigma": sigma, "cutoff": cut}


@njit(cache=True)
def _xbs_rewire(
    u: np.ndarray, v: np.ndarray, deg: np.ndarray, n: int, s_now: float, s_target: float,
    assortative: bool, n_attempts: int, seed: int,
) -> float:  # pragma: no cover - компілюється numba
    """Перемонтовка Xulvi-Brunet–Sokolov: дві випадкові пари ребер, чотири кінці
    впорядковуються за степенем і з'єднуються «сильний із сильним» (асортативно) або
    «сильний зі слабким» (дисасортативно). Приймаються лише кроки, що наближають
    S = Σ k_u k_v до s_target; зупинка, щойно ціль досягнуто. Степені зберігаються."""
    np.random.seed(seed)
    m = len(u)
    present = Dict.empty(key_type=types.int64, value_type=types.boolean)
    for i in range(m):
        present[min(u[i], v[i]) * n + max(u[i], v[i])] = True
    up = s_target > s_now
    for _ in range(n_attempts):
        if (up and s_now >= s_target) or (not up and s_now <= s_target):
            break
        i = np.random.randint(m)
        j = np.random.randint(m)
        if i == j:
            continue
        q = np.array([u[i], v[i], u[j], v[j]])
        if q[0] == q[2] or q[0] == q[3] or q[1] == q[2] or q[1] == q[3]:
            continue
        kq = deg[q]
        o = np.argsort(-kq)
        if assortative:
            a, b, c, d = q[o[0]], q[o[1]], q[o[2]], q[o[3]]
        else:
            a, b, c, d = q[o[0]], q[o[3]], q[o[1]], q[o[2]]
        k1 = min(a, b) * n + max(a, b)
        k2 = min(c, d) * n + max(c, d)
        if k1 in present or k2 in present:
            continue
        delta = deg[a] * deg[b] + deg[c] * deg[d] - deg[u[i]] * deg[v[i]] - deg[u[j]] * deg[v[j]]
        if (up and delta <= 0) or (not up and delta >= 0):
            continue
        del present[min(u[i], v[i]) * n + max(u[i], v[i])]
        del present[min(u[j], v[j]) * n + max(u[j], v[j])]
        present[k1] = True
        present[k2] = True
        u[i], v[i], u[j], v[j] = a, b, c, d
        s_now += delta
    return s_now


def rewire_to_assortativity(
    G: nx.Graph, r_target: float, seed: int, max_attempts_per_edge: float = 200.0
) -> tuple[nx.Graph, float]:
    """Перемонтовка G (вузли 0..n−1) до асортативності ≈ r_target зі збереженням степенів;
    повертає (граф, досягнуте r)."""
    edges = np.asarray(list(G.edges()), dtype=np.int64).reshape(-1, 2)
    n = G.number_of_nodes()
    u, v = edges[:, 0].copy(), edges[:, 1].copy()
    deg = np.bincount(np.concatenate((u, v)), minlength=n).astype(np.float64)
    m = float(len(u))
    x, y = deg[u], deg[v]
    b = float(np.sum(x + y) / (2 * m))
    c = float(np.sum(x**2 + y**2) / (2 * m))
    var = c - b**2
    s_now = float(np.sum(x * y))
    s_target = m * (r_target * var + b**2)
    s_end = _xbs_rewire(u, v, deg, n, s_now, s_target, r_target > (s_now / m - b**2) / var,
                        int(max_attempts_per_edge * m), seed % (2**32))
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(zip(u.tolist(), v.tolist()))
    return g, float((s_end / m - b**2) / var)


def _assort(sign: float) -> Callable[..., tuple[nx.Graph, dict]]:
    def gen(n: int, k: float, rng: np.random.Generator, seed: int) -> tuple[nx.Graph, dict]:
        g, params = _cm_pl(n, k, rng, seed)
        g, r = rewire_to_assortativity(g, sign * R_TARGET, seed)
        return g, {**params, "r_target": sign * R_TARGET, "r_built": r}
    return gen


def _cp(n: int, k: float, rng: np.random.Generator, seed: int) -> tuple[nx.Graph, dict]:
    import random

    scale = min(1.0, 2000.0 / n)
    p_cc = float(rng.uniform(0.25, 0.5)) * scale
    p_cp = float(rng.uniform(0.02, 0.05)) * scale
    u = float(rng.uniform(0.0, 0.05))
    p_pp = u * p_cp
    c = max(2, round(CP_CORE_FRAC * n))
    ig.set_random_number_generator(random.Random(seed))
    try:
        g = ig.Graph.SBM([[p_cc, p_cp], [p_cp, p_pp]], [c, n - c])
    finally:
        ig.set_random_number_generator(random)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(g.get_edgelist())
    return G, {"p_cc": p_cc, "p_cp": p_cp, "p_pp": p_pp, "core_size": c}


GENERATORS: dict[str, Callable[..., tuple[nx.Graph, dict[str, Any]]]] = {
    "er": _er, "ba": _ba, "hk": _hk, "ws": _ws, "lfr": _lfr,
    "cm_pl": _cm_pl, "cm_ln": _cm_ln, "assort_pos": _assort(1.0),
    "assort_neg": _assort(-1.0), "cp": _cp,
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
