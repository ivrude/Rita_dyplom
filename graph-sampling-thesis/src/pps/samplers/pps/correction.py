"""Етап 3 PPS: ітеративна корекція вибірки за сурогатною цільовою функцією.

J(S) = Σ λ_k · d_k / Σ λ_k по «швидких» властивостях:
- degree, clustering, kcore — KS-відстань між розподілами в G і в S (як у compare_profiles);
- strata — відстань повної варіації між частками страт у G і в S (м'яка вимога
  стратифікації: етап 2 дає TV ≈ 0, корекція може відступити від неї, якщо це вигідно);
- assort, hierarchy — відхилення параметрів закономірностей (варіант pps_patterns, H3):
  |r(S) − r(G)| / 2 для асортативності та min(1, |α(S) − α(G)|) для C(k) ~ k^−α.

Ходи: «обмін» (вилучити u ∈ S, додати v ∉ S), «вилучення» (u з малим степенем у S),
«додавання» (v ∉ S). Тож змінюється не лише склад, а й кількість вузлів — за
фіксованого бюджету ребер це єдиний спосіб змінити середній степінь вибірки.
Пакет ходів приймається, якщо J зменшується і ρ·m ≤ |E_S| ≤ hi. Розмір пакета
адаптивний (÷2 після відхилення, ×2 після прийняття). Зупинка — n_iter ітерацій або
patience відхилень поспіль.

Степені й трикутники у S підтримуються інкрементно; kcore перераховується повністю
(повільно, тому за замовчуванням не використовується).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np
import scipy.sparse as sp

from pps.samplers._common import IndexedSet, UniformStream
from pps.samplers.pps.profiling import GraphProfile

FAST_PROPERTIES = ("degree", "clustering", "kcore", "strata", "assort", "hierarchy")
DEFAULT_PROPERTIES = ("degree", "clustering", "strata")
PATTERN_PROPERTIES = ("degree", "clustering", "assort", "hierarchy")


@dataclass
class CorrectionInfo:
    j_initial: float
    j_final: float
    iterations: int
    accepted: int
    n_initial: int
    n_final: int


def ks_presorted(ref_sorted: np.ndarray, sample: np.ndarray) -> float:
    """Двовибіркова KS-статистика; ref_sorted уже відсортований (економить сортування G)."""
    if len(ref_sorted) == 0 and len(sample) == 0:
        return 0.0
    if len(ref_sorted) == 0 or len(sample) == 0:
        return 1.0
    s = np.sort(sample)
    vals = np.concatenate([ref_sorted, s])
    f_ref = np.searchsorted(ref_sorted, vals, side="right") / len(ref_sorted)
    f_s = np.searchsorted(s, vals, side="right") / len(s)
    return float(np.max(np.abs(f_ref - f_s)))


def _clustering(deg: np.ndarray, tri: np.ndarray) -> np.ndarray:
    d = deg.astype(np.float64)
    denom = d * (d - 1.0)
    out = np.zeros(len(d))
    mask = denom > 0
    out[mask] = 2.0 * tri[mask] / denom[mask]
    return out


def assortativity_sub(sub: sp.csr_array) -> float:
    """r за симетричною 0/1-матрицею суміжності (степені — у цьому ж графі)."""
    deg = np.asarray(sub.sum(axis=1)).ravel().astype(np.float64)
    coo = sp.triu(sub, k=1).tocoo()
    if coo.nnz < 2:
        return 0.0
    x, y = deg[coo.row], deg[coo.col]
    a, b = float(np.mean(x * y)), float(np.mean((x + y) / 2))
    c = float(np.mean((x**2 + y**2) / 2))
    den = c - b * b
    return (a - b * b) / den if den > 0 else 0.0


def hierarchy_alpha(deg: np.ndarray, clust: np.ndarray) -> float:
    """α у C(k) ~ k^−α: зважений МНК log C(k) від log k (k ≥ 2, C(k) > 0); 0, якщо точок < 3."""
    mask = deg >= 2
    ks, inv, counts = np.unique(deg[mask], return_inverse=True, return_counts=True)
    ck = np.bincount(inv, weights=clust[mask], minlength=len(ks)) / np.maximum(counts, 1)
    ok = ck > 0
    if ok.sum() < 3:
        return 0.0
    x, y, w = np.log(ks[ok].astype(np.float64)), np.log(ck[ok]), counts[ok].astype(np.float64)
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    var = float(np.sum(w * (x - xm) ** 2))
    return -float(np.sum(w * (x - xm) * (y - ym)) / var) if var > 0 else 0.0


def _weights(props: Sequence[str], weights: Mapping[str, float] | None) -> dict[str, float]:
    unknown = set(props) - set(FAST_PROPERTIES)
    if unknown or not props:
        raise ValueError(f"Корекція підтримує властивості {FAST_PROPERTIES}, отримано {props}")
    lam = {p: (weights or {}).get(p, 1.0 if not weights else 0.0) for p in props}
    total = sum(lam.values())
    if total <= 0 or any(w < 0 for w in lam.values()):
        raise ValueError("Ваги λ_k мають бути невід'ємні з додатною сумою")
    return {p: w / total for p, w in lam.items()}


class Objective:
    """Еталонне (неінкрементне) обчислення J(S) і |E_S| — для перевірки та тестів."""

    def __init__(
        self,
        gp: GraphProfile,
        properties: Sequence[str] = DEFAULT_PROPERTIES,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        self.gp = gp
        self.props = tuple(properties)
        self.lam = _weights(self.props, weights)
        self.ref = {
            "degree": np.sort(gp.degree),
            "clustering": np.sort(gp.clustering),
            "strata": gp.stratum_sizes / max(1, gp.csr.n),
        }
        if "kcore" in self.props:
            self.ref["kcore"] = np.sort(gp.kcore)
        self.r_g = assortativity_sub(gp.adj) if "assort" in self.props else 0.0
        self.alpha_g = (hierarchy_alpha(gp.degree, gp.clustering)
                        if "hierarchy" in self.props else 0.0)

    def evaluate(self, idx: np.ndarray, deg: np.ndarray, tri: np.ndarray, m: int) -> float:
        j = 0.0
        for p in self.props:
            if p == "degree":
                d = ks_presorted(self.ref[p], deg)
            elif p == "clustering":
                d = ks_presorted(self.ref[p], _clustering(deg, tri))
            elif p == "strata":
                share = np.bincount(self.gp.strata[idx], minlength=self.gp.n_strata)
                d = 0.5 * float(np.abs(share / max(1, len(idx)) - self.ref[p]).sum())
            elif p == "assort":
                sub = sp.csr_array(self.gp.adj[idx][:, idx])
                d = abs(assortativity_sub(sub) - self.r_g) / 2.0
            elif p == "hierarchy":
                d = min(1.0, abs(hierarchy_alpha(deg, _clustering(deg, tri)) - self.alpha_g))
            else:
                sub = self.gp.adj[idx][:, idx]
                core = nx.core_number(nx.from_scipy_sparse_array(sub))
                d = ks_presorted(self.ref[p], np.fromiter(core.values(), dtype=np.int64))
            j += self.lam[p] * d
        return j

    def __call__(self, idx: np.ndarray) -> tuple[float, int]:
        idx = np.sort(np.asarray(idx, dtype=np.int64))
        sub = self.gp.adj[idx][:, idx]
        deg = np.asarray(sub.sum(axis=1)).ravel()
        tri = np.asarray((sub @ sub).multiply(sub).sum(axis=1)).ravel() / 2.0
        m = sub.nnz // 2
        return self.evaluate(idx, deg, tri, m), m


class IncrementalState:
    """S разом зі степенями (cnt — кількість сусідів у S для кожного вузла G) і трикутниками."""

    def __init__(self, gp: GraphProfile, nodes: np.ndarray) -> None:
        self.gp = gp
        n = gp.csr.n
        self.in_s = np.zeros(n, dtype=bool)
        self.cnt = np.zeros(n, dtype=np.int64)
        self.tri = np.zeros(n, dtype=np.int64)
        self.members = IndexedSet()
        self.m = 0
        for v in np.asarray(nodes, dtype=np.int64).tolist():
            self.add(v)

    def _common(self, nb_s: np.ndarray, w: int) -> np.ndarray:
        return np.intersect1d(nb_s, self.gp.csr.neighbors(w), assume_unique=True)

    def add(self, v: int) -> None:
        nbrs = self.gp.csr.neighbors(v)
        nb_s = nbrs[self.in_s[nbrs]]
        total = 0
        for w in nb_s.tolist():
            k = len(self._common(nb_s, w))
            self.tri[w] += k
            total += k
        self.tri[v] = total // 2
        self.m += len(nb_s)
        self.in_s[v] = True
        self.cnt[nbrs] += 1
        self.members.add(v)

    def remove(self, u: int) -> None:
        self.in_s[u] = False
        nbrs = self.gp.csr.neighbors(u)
        nb_s = nbrs[self.in_s[nbrs]]
        for w in nb_s.tolist():
            self.tri[w] -= len(self._common(nb_s, w))
        self.tri[u] = 0
        self.m -= len(nb_s)
        self.cnt[nbrs] -= 1
        self.members.discard(u)

    def indices(self) -> np.ndarray:
        return np.flatnonzero(self.in_s)


def correct(
    gp: GraphProfile,
    nodes: Sequence[int],
    target_edges: int,
    rng: np.random.Generator,
    *,
    mode: str = "connected",
    p_local: float = 1.0,
    properties: Sequence[str] = DEFAULT_PROPERTIES,
    weights: Mapping[str, float] | None = None,
    n_iter: int = 600,
    batch_frac: float = 0.01,
    patience: int = 100,
    tol: float = 0.05,
) -> tuple[np.ndarray, CorrectionInfo]:
    """Покращує вибірку nodes (індекси в gp.csr) і повертає нові індекси та статистику."""
    objective = Objective(gp, properties, weights)
    csr = gp.csr
    n = csr.n
    st = IncrementalState(gp, np.asarray(nodes, dtype=np.int64))

    def current_j() -> float:
        idx = st.indices()
        return objective.evaluate(idx, st.cnt[idx], st.tri[idx], st.m)

    j = current_j()
    n0 = len(st.members)
    info = CorrectionInfo(j, j, 0, 0, n0, n0)
    if n_iter <= 0 or n0 == 0 or n0 == n:
        return st.indices(), info

    lo, hi = target_edges, max(st.m, math.ceil(target_edges * (1.0 + tol)))
    u01 = UniformStream(rng)
    deg = csr.degrees
    b_max = max(1, round(batch_frac * n0))
    batch, rejects = b_max, 0

    def propose_in() -> int | None:
        if mode == "connected" and u01.next() < p_local:
            for _ in range(5):
                x = st.members.choice(u01.next())
                if deg[x]:
                    v = int(csr.indices[csr.indptr[x] + int(u01.next() * deg[x])])
                    if not st.in_s[v]:
                        return v
        for _ in range(50):
            v = int(u01.next() * n)
            if not st.in_s[v]:
                return v
        return None

    def propose_out() -> int:
        # Турнір із 3: вилучаємо вузол з найменшим степенем у S
        cands = [st.members.choice(u01.next()) for _ in range(3)]
        return min(cands, key=lambda x: st.cnt[x])

    for it in range(1, n_iter + 1):
        info.iterations = it
        log: list[tuple[str, int]] = []
        for _ in range(batch):
            r = u01.next()
            if (r < 0.75 or len(st.members) <= 2) and (v := propose_in()) is not None:
                st.add(v)
                log.append(("add", v))
            if (r < 0.5 or 0.75 <= r) and len(st.members) > 2:
                u = propose_out() if r >= 0.75 else st.members.choice(u01.next())
                st.remove(u)
                log.append(("remove", u))
        if not log:
            break
        j_new = current_j() if lo <= st.m <= hi else math.inf
        if j_new < j - 1e-12:
            j, rejects = j_new, 0
            info.accepted += 1
            batch = min(b_max, batch * 2)
        else:
            for op, x in reversed(log):
                if op == "add":
                    st.remove(x)
                else:
                    st.add(x)
            rejects += 1
            batch = max(1, batch // 2)
            if rejects >= patience:
                break
    info.j_final = j
    info.n_final = len(st.members)
    return st.indices(), info
