"""PPS (Property-Preserving Sampling), етапи 1–3.

1. Профілювання: страти — спільноти Лувена (n_deg_bins=1, за замовчуванням) або
   «спільнота × логарифмічний інтервал степеня» (n_deg_bins>1; гірше — див. E3).
2. Стратифікований семплінг під бюджет |E_S| ≈ ρ·m (режим proportional | connected).
3. Ітеративна корекція (додавання/вилучення/обмін вузлів) за сурогатною ціллю J,
   куди входять розподіли степеня й кластеризації та відхилення від часток страт.

Етапи 4–5 (оцінювачі Горвіца–Томпсона, CSR-стиснення) — далі.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict

import networkx as nx
import numpy as np

from pps.samplers._common import edge_budget
from pps.samplers.pps.correction import DEFAULT_PROPERTIES, CorrectionInfo, correct
from pps.samplers.pps.profiling import GraphProfile, build_profile, get_profile
from pps.samplers.pps.stratified import MODES, stratified_sample


def pps(
    G: nx.Graph,
    rho: float,
    seed: int,
    *,
    mode: str = "connected",
    correction: bool = True,
    n_deg_bins: int = 1,
    min_comm_size: int = 20,
    profile_seed: int = 0,
    p_local: float = 1.0,
    tournament: int = 3,
    properties: Sequence[str] = DEFAULT_PROPERTIES,
    weights: Mapping[str, float] | None = None,
    n_iter: int = 600,
    batch_frac: float = 0.01,
    patience: int = 100,
    tol: float = 0.05,
) -> nx.Graph:
    """Вибірка PPS з оригінальними ID вузлів; статистика — у S.graph["pps"].

    Профіль (етап 1) залежить лише від G і profile_seed та кешується, тож результат
    для фіксованого seed відтворюваний, а повторні запуски не перераховують Лувена.
    """
    target = edge_budget(G.number_of_edges(), rho)
    if target == 0:
        return nx.Graph()
    if mode not in MODES:
        raise ValueError(f"mode має бути одним із {MODES}, отримано {mode!r}")
    rng = np.random.default_rng(seed)
    gp = get_profile(G, n_deg_bins, min_comm_size, profile_seed)
    grower = stratified_sample(
        gp, target, rng, mode=mode, p_local=p_local, tournament=tournament
    )
    idx = np.asarray(grower.order, dtype=np.int64)
    info: CorrectionInfo | None = None
    if correction:
        idx, info = correct(
            gp, idx, target, rng, mode=mode, p_local=p_local, properties=properties,
            weights=weights, n_iter=n_iter, batch_frac=batch_frac, patience=patience,
            tol=tol,
        )
    S = G.subgraph([gp.csr.nodes[i] for i in idx.tolist()]).copy()
    S.graph["pps"] = {
        "mode": mode,
        "n_strata": gp.n_strata,
        **(asdict(info) if info is not None else {}),
    }
    return S


__all__ = ["GraphProfile", "build_profile", "correct", "get_profile", "pps", "stratified_sample"]
