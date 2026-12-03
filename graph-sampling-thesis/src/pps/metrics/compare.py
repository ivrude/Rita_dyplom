"""Порівняння профілів: d_k та узагальнена відстань D(G, S) = Σ λ_k · d_k."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from pps.metrics.distances import (
    ks_distance,
    nmi_distance,
    rank_distance,
    relative_difference,
)
from pps.metrics.properties import PROPERTIES, Profile

DISTANCES: dict[str, Callable[[Any, Any], float]] = {
    "degree": ks_distance,
    "clustering": ks_distance,
    "eff_diameter": relative_difference,
    "communities": nmi_distance,
    "kcore": ks_distance,
    "pagerank": rank_distance,
}


def compare_profiles(
    pg: Profile,
    ps: Profile,
    weights: Mapping[str, float] | None = None,
    properties: Iterable[str] | None = None,
) -> dict[str, float]:
    """Повертає {"d_<властивість>": ..., "D": ...}.

    Ваги λ_k нормуються до суми 1 (порожні/None — рівні ваги), тож D ∈ [0, 1].
    Властивості без явної ваги за непорожнього weights отримують вагу 0.
    """
    props = (
        tuple(properties)
        if properties is not None
        else tuple(p for p in PROPERTIES if p in pg and p in ps)
    )
    if not props:
        raise ValueError("Немає спільних властивостей для порівняння")
    out: dict[str, float] = {}
    for p in props:
        if p not in pg or p not in ps:
            raise KeyError(f"Властивість {p!r} відсутня в одному з профілів")
        out[f"d_{p}"] = DISTANCES[p](pg[p], ps[p])
    lam = {p: 1.0 for p in props} if not weights else {p: weights.get(p, 0.0) for p in props}
    if any(w < 0 for w in lam.values()):
        raise ValueError("Ваги λ_k мають бути невід'ємними")
    total = sum(lam.values())
    if total <= 0:
        raise ValueError("Сума ваг λ_k має бути додатною")
    out["D"] = sum(lam[p] * out[f"d_{p}"] for p in props) / total
    return out
