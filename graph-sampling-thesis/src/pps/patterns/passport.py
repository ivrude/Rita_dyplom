"""Паспорт закономірностей Π(G): параметри, довірчі інтервали й висновок перевірки.

Каталог (розд. 3.2 плану, ред. 2):
    heavy_tail      — важкохвостий розподіл степенів (степеневий закон проти експоненційного)
    scale_free      — строгий степеневий закон (критерій згоди + альтернативи)
    small_world     — малосвітовість σ (нуль: G(n, m))
    hierarchy       — ієрархічність КЛАСТЕРИЗАЦІЇ: C(k) ~ k^−α і C̄ понад нуль-модель зі
                      збереженням степенів (не ієрархічна організація спільнот)
    assortativity   — кореляції степенів r, k_nn(k) ~ k^μ
    communities     — модулярність Q понад нуль-модель
    core_periphery  — модель Боргатті–Евереттa: cp_corr понад нуль-модель (k-ядра — описово)
    densification   — m ~ n^a, a > 1; закономірність розвитку — лише за часовими зрізами

Висновок кожної закономірності — accepted / rejected / inconclusive за єдиним правилом
(docs/methodology.md):
    accepted     — є статистичні докази НАЯВНОСТІ (H0 «закономірності немає» відхилено і
                   ефект не менший за поріг, де він є);
    rejected     — є докази ПРОТИ (значуще протилежне відхилення z < −2, модель відхилено
                   тестом згоди / LR, або ДІ параметра в зоні еквівалентності нулю);
    inconclusive — решта; невідхилення H0 НЕ є доказом відсутності закономірності.
Мотиви та ієрархічна модулярність у каталог свідомо не входять (перспективи).
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import pandas as pd

from pps.metrics.properties import degree_sequence
from pps.patterns.assort import assortativity_verdict, degree_correlations
from pps.patterns.clustering_degree import hierarchy_exponent, hierarchy_verdict
from pps.patterns.mesoscale import (
    community_structure,
    community_verdict,
    core_structure,
    core_verdict,
    densification,
    densification_verdict,
)
from pps.patterns.nulls import null_ensemble_stats, zscores
from pps.patterns.powerlaw_fit import (
    compare_alternatives,
    fit_power_law,
    gof_pvalue,
    heavy_tail_verdicts,
)
from pps.patterns.smallworld import small_world, small_world_verdict
from pps.patterns.stats import basic_stats, core_periphery_fit, cp_stats, to_igraph

PATTERNS: tuple[str, ...] = (
    "heavy_tail", "scale_free", "small_world", "hierarchy",
    "assortativity", "communities", "core_periphery", "densification",
)
VERDICTS = ("accepted", "rejected", "inconclusive")
NOT_APPLICABLE = "–"            # ущільнення для графа без часових даних (лише в таблицях)
Z_THRESHOLD = 2.0
NAN_CI = (float("nan"), float("nan"))


@dataclass
class PatternResult:
    pattern: str
    verdict: str
    params: dict[str, float] = field(default_factory=dict)
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)


def _z(null_z: dict[str, dict[str, float]], key: str) -> float:
    return float(null_z.get(key, {}).get("z", float("nan")))


def passport(
    G: nx.Graph,
    seed: int = 0,
    patterns: Iterable[str] | None = None,
    null_model: str = "edge_swap",
    n_null: int = 20,
    n_boot: int = 100,
    n_sources: int = 200,
    null_z: dict[str, dict[str, float]] | None = None,
    node_time: Mapping[Hashable, float] | None = None,
) -> list[PatternResult]:
    """Обчислює паспорт закономірностей G.

    null_z — готові z-оцінки basic_stats відносно нуля (щоб не рахувати ансамбль двічі,
    напр. в E10); інакше ансамбль null_model з n_null реалізацій будується тут.
    node_time — час появи вузлів (якщо є): ущільнення за часовими зрізами, а не BFS.
    """
    pats = tuple(patterns) if patterns is not None else PATTERNS
    unknown = set(pats) - set(PATTERNS)
    if unknown:
        raise ValueError(f"Невідомі закономірності: {sorted(unknown)}")
    need_null = {"hierarchy", "assortativity", "communities", "core_periphery"} & set(pats)
    if null_z is None and need_null:
        null = null_ensemble_stats(G, basic_stats, null_model, n_null, seed)
        null_z = zscores(basic_stats(G, seed), null)
    null_z = dict(null_z or {})
    if "core_periphery" in pats and "cp_corr" not in null_z:
        # Готові z-оцінки (напр. зі старого nulls.csv) без cp_corr — окремий ансамбль
        cp_null = null_ensemble_stats(G, cp_stats, null_model, n_null, seed)
        null_z.update(zscores(cp_stats(G, seed), cp_null))
    out: list[PatternResult] = []

    if {"heavy_tail", "scale_free"} & set(pats):
        deg = degree_sequence(G)
        fit = fit_power_law(deg)
        p_gof = gof_pvalue(deg, fit, n_boot=n_boot, seed=seed)
        comps = compare_alternatives(deg, fit)
        heavy, sf = heavy_tail_verdicts(p_gof, comps)
        params = {"gamma": fit.gamma, "k_min": float(fit.k_min), "n_tail": float(fit.n_tail),
                  "ks": fit.ks, "p_gof": p_gof}
        for name, c in comps.items():
            params[f"R_{name}"] = c.R
            params[f"p_{name}"] = c.p
        ci = {"gamma": fit.gamma_ci}
        if "heavy_tail" in pats:
            out.append(PatternResult("heavy_tail", heavy, dict(params), dict(ci)))
        if "scale_free" in pats:
            out.append(PatternResult("scale_free", sf, dict(params), dict(ci)))

    if "small_world" in pats:
        sw = small_world(G, n_sources=n_sources, seed=seed)
        out.append(PatternResult(
            "small_world", small_world_verdict(sw),
            {k: sw[k] for k in ("sigma", "C", "L", "C_rand", "L_rand", "gamma_C", "lambda_L",
                                "eff_diameter")},
            {"sigma": sw["sigma_ci"]},
        ))

    if "hierarchy" in pats:
        h = hierarchy_exponent(G)
        z = _z(null_z, "C_avg")
        out.append(PatternResult(
            "hierarchy", hierarchy_verdict(h, z, Z_THRESHOLD),
            {"alpha": h["alpha"], "r2": h["r2"], "C_avg": h["C_avg"], "z_C_avg": z,
             "z_C": _z(null_z, "C")},
            {"alpha": h["alpha_ci"]},
        ))

    if "assortativity" in pats:
        a = degree_correlations(G)
        z = _z(null_z, "r")
        out.append(PatternResult(
            "assortativity", assortativity_verdict(a, z, Z_THRESHOLD),
            {"r": a["r"], "mu": a["mu"], "z_r": z},
            {"r": a["r_ci"], "mu": a["mu_ci"]},
        ))

    if "communities" in pats:
        c = community_structure(G, seed)
        z = _z(null_z, "Q")
        out.append(PatternResult(
            "communities", community_verdict(c, z, Z_THRESHOLD),
            {**{k: float(v) for k, v in c.items()}, "z_Q": z},
        ))

    if "core_periphery" in pats:
        k = core_structure(G)
        cp = core_periphery_fit(to_igraph(G))
        z = _z(null_z, "cp_corr")
        out.append(PatternResult(
            "core_periphery", core_verdict(z, Z_THRESHOLD),
            {"k_max": float(k["k_max"]), "top_core_share": k["top_core_share"],
             "cp_corr": cp["cp_corr"], "cp_core_frac": cp["cp_core_frac"], "z_cp": z},
        ))

    if "densification" in pats:
        d = densification(G, seed=seed, node_time=node_time)
        out.append(PatternResult(
            "densification", densification_verdict(d),
            {"a": d["a"], "r2": d["r2"], "temporal": float(d["method"] == "temporal")},
            {"a": d["a_ci"]},
        ))
    return out


def passport_frame(results: list[PatternResult], **ids: Any) -> pd.DataFrame:
    """Довга таблиця: [ids...], pattern, verdict, param, value, ci_low, ci_high."""
    rows = []
    for res in results:
        for p, val in res.params.items():
            lo, hi = res.ci.get(p, NAN_CI)
            rows.append({**ids, "pattern": res.pattern, "verdict": res.verdict, "param": p,
                         "value": float(val), "ci_low": float(lo), "ci_high": float(hi)})
    return pd.DataFrame(rows)


def verdict_table(frame: pd.DataFrame, index: str = "dataset") -> pd.DataFrame:
    """Таблиця «граф × закономірність» із висновками (для E9).

    Ущільнення — закономірність розвитку: для графів без часових зрізів (temporal = 0)
    замість висновку ставиться «–» (не застосовна до статичного графа).
    """
    v = frame.drop_duplicates([index, "pattern"]).pivot(index=index, columns="pattern",
                                                         values="verdict")
    v = v[[p for p in PATTERNS if p in v.columns]]
    if "densification" in v.columns and "param" in frame.columns:
        t = frame[(frame["pattern"] == "densification") & (frame["param"] == "temporal")]
        static = t.loc[t["value"] == 0, index]
        v = v.astype(object)
        v.loc[v.index.isin(static), "densification"] = NOT_APPLICABLE
    return v


def passport_vector(results: list[PatternResult]) -> dict[str, float]:
    """Плоский вектор параметрів «pattern.param» — ознаки для класифікації графів (E11).

    scale_free пропущено (ті самі параметри, що й heavy_tail); NaN лишаються — їх
    заповнює класифікатор.
    """
    return {f"{r.pattern}.{k}": float(v) for r in results for k, v in r.params.items()
            if r.pattern != "scale_free"}
