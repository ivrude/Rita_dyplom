"""Відстані d_k між властивостями; кожна нормована до [0, 1] (0 — збіг)."""
from __future__ import annotations

from collections.abc import Hashable, Mapping

import numpy as np
from scipy.stats import ks_2samp, spearmanr
from sklearn.metrics import normalized_mutual_info_score


def ks_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Статистика Колмогорова–Смирнова між двома вибірками (розподілами)."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) == 0 and len(y) == 0:
        return 0.0
    if len(x) == 0 or len(y) == 0:
        return 1.0
    return float(ks_2samp(x, y).statistic)


def relative_difference(a: float, b: float) -> float:
    """|a − b| / max(|a|, |b|) ∈ [0, 1]."""
    m = max(abs(a), abs(b))
    return 0.0 if m == 0 else float(min(1.0, abs(a - b) / m))


def nmi_distance(lg: Mapping[Hashable, int], ls: Mapping[Hashable, int]) -> float:
    """1 − NMI між розбиттями на спільних вузлах."""
    common = [v for v in ls if v in lg]
    if len(common) < 2:
        return 1.0
    a = [lg[v] for v in common]
    b = [ls[v] for v in common]
    return float(1.0 - normalized_mutual_info_score(a, b))


def rank_distance(pg: Mapping[Hashable, float], ps: Mapping[Hashable, float]) -> float:
    """(1 − ρ_Спірмена) / 2 між оцінками на спільних вузлах.

    Якщо кореляцію не визначено (стала послідовність) — 0.5 (як за відсутності зв'язку).
    """
    common = [v for v in ps if v in pg]
    if len(common) < 3:
        return 1.0
    r = spearmanr([pg[v] for v in common], [ps[v] for v in common]).statistic
    if not np.isfinite(r):
        return 0.5
    return float(min(1.0, max(0.0, (1.0 - r) / 2.0)))
