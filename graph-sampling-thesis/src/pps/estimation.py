"""Етап 4 PPS: оцінювачі Горвіца–Томпсона (HT) характеристик G за вибіркою S.

Модель спостереження. Для кожного вузла i ∈ S зберігаються його локальні характеристики
в G — степінь d_i і кількість трикутників t_i (кілька чисел на вузол) — а також ребра
індукованого підграфа S та ймовірність включення π_i. Оцінки (w_i = 1/π_i):

    n̂ = Σ w_i                          — кількість вузлів (HT)
    m̂ = ½ Σ w_i d_i                    — кількість ребер (HT)
    d̄̂ = Σ w_i d_i / Σ w_i              — середній степінь (Гаєк, відношення двох HT)
    T̂ = ⅓ Σ w_i t_i                    — трикутники (HT за вузловими t_i)
    T̂_S = Σ_{трикутники ijk ⊂ S} w_i w_j w_k — трикутники лише за підграфом S
                                          (наближення π_ijk ≈ π_i π_j π_k)
    C̄̂ = Σ w_i c_i / Σ w_i              — середня локальна кластеризація (Гаєк)
    P̂(d ≤ k) = Σ w_i [d_i ≤ k] / Σ w_i  — розподіл степенів (Гаєк)

Ймовірності включення π задаються трьома способами:
- **naive** — вибірку вважають рівномірною: π_i ≡ √ρ (для бюджету ρ·m ребер в індукованому
  підграфі рівномірна вибірка вузлів має частку ≈ √ρ). Це «оцінка без поправок».
- **design** — аналітичне наближення за схемою семплера (див. design_pi); для PPS це
  частка вибраних вузлів у страті семплера (спільноті), n_h / N_h. Для FF виразу немає.
- **poststrat** — пост-стратифікація для будь-якого семплера: клітинки c = «спільнота ×
  логарифмічний інтервал степеня в G», π_i = n_c / N_c. Потрібні лише d_i вузлів вибірки
  і таблиця розмірів клітинок N_c (сотні чисел), які зберігаються разом із S. Виправляє
  зсув за степенем, який дають локальне зростання й турнірний вибір (E5).
- **empirical** — частоти включення за R пробними запусками з іншими seed:
  π̂_i = (c_i + 1) / (R + 1), де c_i — кількість пробних вибірок із вузлом i
  (+1 — сама оцінювана вибірка, тож π̂_i > 0).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

TARGETS: tuple[str, ...] = (
    "n", "m", "mean_degree", "triangles", "triangles_sub", "avg_clustering",
)
PI_TYPES: tuple[str, ...] = ("naive", "design", "poststrat", "empirical")

_UNIFORM = ("random_node", "mhrw")


def naive_pi(k: int, rho: float) -> np.ndarray:
    """Рівномірне припущення π_i ≡ √ρ для k вузлів вибірки."""
    return np.full(k, np.sqrt(rho))


def has_design(method: str) -> bool:
    """Чи має метод аналітичне наближення π (design_pi не повертає None)."""
    return method in (*_UNIFORM, "random_walk", "random_edge") or method.startswith("pps")


def design_pi(
    method: str,
    idx: np.ndarray,
    degree: np.ndarray,
    m: int,
    rho: float,
    strata: np.ndarray | None = None,
) -> np.ndarray | None:
    """Аналітичне наближення π_i для вузлів idx (позиції в G); None — якщо його немає.

    - random_node, mhrw: рівномірна стаціонарна ймовірність, π_i = |S| / n;
    - random_walk: стаціонарний розподіл ∝ d_i, π_i = min(1, |S|·d_i / 2m);
    - random_edge: вузол потрапляє, якщо вибрано хоч одне з d_i ребер,
      π_i = 1 − (1 − ρ)^{d_i};
    - pps*: стратифікована схема, π_i = n_h / N_h для страти h вузла i (потрібні strata).
    """
    if not has_design(method):
        return None
    n, k = len(degree), len(idx)
    if k == 0:
        return np.zeros(0)
    if method in _UNIFORM:
        return np.full(k, k / n)
    if method == "random_walk":
        return np.minimum(1.0, k * degree[idx] / (2 * m))
    if method == "random_edge":
        return 1.0 - (1.0 - rho) ** degree[idx]
    if method.startswith("pps"):
        if strata is None:
            raise ValueError("для PPS потрібні страти G (strata)")
        return stratified_pi(idx, strata)
    raise AssertionError(method)


def stratified_pi(idx: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """π_i = n_c / N_c: частка вибраних вузлів у клітинці c вузла i (cells — для всіх вузлів G)."""
    if len(idx) == 0:
        return np.zeros(0)
    sizes = np.bincount(cells, minlength=int(cells.max()) + 1)
    taken = np.bincount(cells[idx], minlength=len(sizes))
    c = cells[idx]
    return taken[c] / sizes[c]


def empirical_pi(counts: np.ndarray, n_pilot: int, idx: np.ndarray) -> np.ndarray:
    """π̂_i = (c_i + 1) / (R + 1) за лічильниками включень c у R пробних вибірках."""
    if n_pilot < 1:
        raise ValueError("потрібен принаймні один пробний запуск")
    return (counts[idx] + 1.0) / (n_pilot + 1.0)


def inclusion_counts(samples: Sequence[np.ndarray], n: int) -> np.ndarray:
    """Скільки разів кожен вузол G (позиції 0..n-1) потрапив у пробні вибірки."""
    c = np.zeros(n, dtype=np.int64)
    for s in samples:
        c[np.asarray(s, dtype=np.int64)] += 1
    return c


def weighted_triangles(a: sp.csr_array, w: np.ndarray) -> float:
    """Σ_{трикутники ijk} w_i w_j w_k для симетричної 0/1-матриці суміжності a.

    trace((D A)^3) = Σ_{ik} w_i w_k A_ik (A D A)_ik; кожен трикутник порахований 6 разів.
    """
    if a.shape[0] == 0:
        return 0.0
    x = a @ sp.diags_array(w) @ a
    c = sp.csr_array(a.multiply(x))
    return float(w @ (c @ w)) / 6.0


def weighted_ks(x: np.ndarray, w: np.ndarray, ref: np.ndarray) -> float:
    """KS між зваженим емпіричним розподілом (x, w) і незваженою вибіркою ref."""
    x, w, ref = np.asarray(x, float), np.asarray(w, float), np.asarray(ref, float)
    if len(x) == 0 or len(ref) == 0 or w.sum() <= 0:
        return 1.0
    grid = np.union1d(x, ref)
    order = np.argsort(x)
    cw = np.cumsum(w[order]) / w.sum()
    pos = np.searchsorted(x[order], grid, side="right")
    fx = np.where(pos > 0, cw[np.maximum(pos - 1, 0)], 0.0)
    fr = np.searchsorted(np.sort(ref), grid, side="right") / len(ref)
    return float(np.max(np.abs(fx - fr)))


def local_triangles(a: sp.csr_array) -> np.ndarray:
    """t_i — кількість трикутників, що містять вузол i."""
    if a.shape[0] == 0:
        return np.zeros(0)
    return np.asarray(sp.csr_array((a @ a).multiply(a)).sum(axis=1)).ravel() / 2.0


def local_clustering(degree: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """c_i = 2 t_i / (d_i (d_i − 1)); 0 для d_i < 2."""
    pairs = degree * (degree - 1.0) / 2.0
    return np.divide(tri, pairs, out=np.zeros(len(tri)), where=pairs > 0)


def ht_estimates(
    a: sp.csr_array, idx: np.ndarray, pi: np.ndarray, degree: np.ndarray, tri: np.ndarray
) -> dict[str, float]:
    """HT-оцінки (див. докстрінг модуля) і KS зваженого розподілу степенів до G.

    a — матриця суміжності G (позиції вузлів), idx — позиції вузлів S, pi — π_i для idx,
    degree і tri — d_i та t_i для всіх вузлів G (використовуються лише значення для idx).
    """
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) == 0:
        return {**dict.fromkeys(TARGETS, 0.0), "ks_degree": 1.0}
    if np.any(pi <= 0) or np.any(pi > 1):
        raise ValueError("π_i мають бути в (0, 1]")
    w = 1.0 / np.asarray(pi, dtype=float)
    d = degree[idx].astype(float)
    t = tri[idx].astype(float)
    sub = sp.csr_array(a[idx][:, idx])
    return {
        "n": float(w.sum()),
        "m": float(w @ d) / 2.0,
        "mean_degree": float(w @ d / w.sum()),
        "triangles": float(w @ t) / 3.0,
        "triangles_sub": weighted_triangles(sub, w),
        "avg_clustering": float(w @ local_clustering(d, t) / w.sum()),
        "ks_degree": weighted_ks(d, w, degree),
    }


def true_values(a: sp.csr_array) -> dict[str, float]:
    """Справжні значення тих самих характеристик G."""
    deg = np.asarray(a.sum(axis=1)).ravel()
    n = a.shape[0]
    tri = local_triangles(a)
    t = float(tri.sum()) / 3.0
    return {
        "n": float(n),
        "m": float(deg.sum()) / 2.0,
        "mean_degree": float(deg.mean()) if n else 0.0,
        "triangles": t,
        "triangles_sub": t,
        "avg_clustering": float(local_clustering(deg, tri).mean()) if n else 0.0,
        "ks_degree": 0.0,
    }


# --- E13: оцінки параметрів закономірностей за поданням ---

PATTERN_TARGETS: tuple[str, ...] = ("gamma", "alpha", "C_avg", "r", "mu")


def _weighted_slope(k: np.ndarray, y: np.ndarray, wk: np.ndarray) -> float:
    """Нахил log y від log k (зважений МНК), лише точки з y > 0."""
    from pps.patterns.clustering_degree import weighted_loglog_fit

    ok = (y > 0) & (wk > 0)
    return float(weighted_loglog_fit(k[ok].astype(float), y[ok], wk[ok])["slope"])


def _by_degree(d: np.ndarray, val: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, ...]:
    """Зважене середнє val за кожним значенням степеня: (k, середнє, сума ваг)."""
    ks, inv = np.unique(d, return_inverse=True)
    sw = np.bincount(inv, weights=w, minlength=len(ks))
    sv = np.bincount(inv, weights=w * val, minlength=len(ks))
    return ks, np.divide(sv, sw, out=np.zeros(len(ks)), where=sw > 0), sw


def pattern_estimates(
    a: sp.csr_array, idx: np.ndarray, w: np.ndarray, degree: np.ndarray, tri: np.ndarray
) -> dict[str, float]:
    """Оцінки параметрів закономірностей G за вузлами idx з вагами w = 1/π_i.

    Вузол вибірки несе d_i і t_i з G; ребра — лише індукованого підграфа S.
    - gamma — зважена ОМП степеневого закону за d_i (k_min за зваженою KS);
    - C_avg — Σ w_i c_i / Σ w_i; alpha — C(k) ~ k^−α за зваженими C(k);
    - r — зважений Пірсон степенів G на кінцях ребер S (вага ребра w_i·w_j,
      наближення π_ij ≈ π_i π_j);
    - mu — k_nn(k) ~ k^μ, де k_nn вузла оцінено за його сусідами в S (ваги w_j).
    З idx = усі вузли й w ≡ 1 дає точні значення для G (так рахується «істина»).
    """
    from pps.patterns.powerlaw_fit import fit_power_law

    nan = float("nan")
    idx = np.asarray(idx, dtype=np.int64)
    out = dict.fromkeys(PATTERN_TARGETS, nan)
    if len(idx) < 3:
        return out
    w = np.asarray(w, dtype=float)
    d = degree[idx].astype(float)
    c = local_clustering(d, tri[idx].astype(float))
    out["gamma"] = fit_power_law(d.astype(np.int64), weights=w).gamma
    out["C_avg"] = float(w @ c / w.sum())
    mask = d >= 2
    ks, ck, sw = _by_degree(d[mask], c[mask], w[mask])
    out["alpha"] = -_weighted_slope(ks, ck, sw)

    sub = sp.csr_array(a[idx][:, idx])
    coo = sp.triu(sub, k=1).tocoo()
    i, j = coo.row, coo.col
    if len(i) >= 2:
        om = w[i] * w[j]
        x, y = d[i], d[j]
        M = om.sum()
        A, B = om @ (x * y) / M, om @ ((x + y) / 2) / M
        C2 = om @ ((x**2 + y**2) / 2) / M
        den = C2 - B**2
        out["r"] = float((A - B**2) / den) if den > 0 else nan
        # k_nn_i ≈ Σ_{j ∈ N_S(i)} w_j d_j / Σ_{j ∈ N_S(i)} w_j
        num = sub @ (w * d)
        den_i = sub @ w
        has = den_i > 0
        knn = num[has] / den_i[has]
        ks2, kk, sw2 = _by_degree(d[has], knn, w[has])
        out["mu"] = _weighted_slope(ks2, kk, sw2)
    return {k: float(v) for k, v in out.items()}
