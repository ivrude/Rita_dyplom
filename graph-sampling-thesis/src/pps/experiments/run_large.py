"""E15: великі графи (категорія даних «в») — масштабованість, точність і обчислювальні витрати.

Графи: реальні великі (com-DBLP, web-NotreDame, roadNet-PA — `scripts/download_data.py
--large`) і синтетичні з відомими параметрами `cm_pl-<n>` (конфігураційна модель зі
степеневим законом, pps.patterns.synthetic; γ і k̄ фіксовані: SYNTH_GAMMA, SYNTH_K).

Для кожного графа один раз (рядки large_cost.csv; час, с, і піковий робочий набір, МБ):
    load        — читання / генерація;
    profile_G   — профіль для D(G, S) (6 властивостей, як у E1–E3);
    theta_G     — θ(G): швидкі параметри закономірностей (pps.patterns.params);
    truth_E13   — клітинки пост-стратифікації й точні значення γ, α, C̄, r, μ (E13);
    pps_profile — етап 1 PPS (Лувен; спільний для pps, pps_nocorr, pps_patterns).
Для кожного методу × запуск (рядки large.csv): час семплінгу, D і d_k, відхилення θ(S)
від θ(G) (deviation), відхилення оцінок E13 naive / poststrat. Витрати на корекцію —
різниця часу pps і pps_nocorr при відповідному виграші в D і θ.

    python -m pps.experiments.run_large --graphs cm_pl-100000 com-DBLP --runs 3
    python -m pps.experiments.run_large --report
"""
from __future__ import annotations

import argparse
import gc
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from pps.estimation import PATTERN_TARGETS, local_triangles, pattern_estimates, stratified_pi
from pps.experiments import run_baselines as rb
from pps.experiments.run_scalability import _mem, load_any
from pps.metrics import compare_profiles
from pps.metrics.properties import profile
from pps.patterns.params import PARAMS, deviation, pattern_params
from pps.patterns.synthetic import cm_pl_graph
from pps.samplers import get_sampler
from pps.samplers.pps import get_profile

TABLES = rb.ROOT / "results" / "tables"
DEFAULT_OUT = TABLES / "large.csv"
METHODS = ("pps", "pps_nocorr", "pps_patterns", "random_node", "mhrw", "random_walk")
DEFAULT_GRAPHS = ("cm_pl-100000", "cm_pl-300000", "cm_pl-1000000",
                  "com-DBLP", "web-NotreDame", "roadNet-PA")
SYNTH_GAMMA = 2.5
SYNTH_K = 8.0
STABLE_TOL = 0.10            # |dev| ≤ 0.10 — параметр відтворено (як у E12)


def is_synthetic(name: str) -> bool:
    return name.startswith("cm_pl-")


def load_graph(name: str, seed: int) -> tuple[nx.Graph, dict[str, float]]:
    """Реальний граф з data/raw або синтетичний cm_pl-<n> з фіксованими γ, k̄."""
    if not is_synthetic(name):
        return load_any(name), {}
    g, params = cm_pl_graph(int(name.split("-", 1)[1]), SYNTH_GAMMA, SYNTH_K, seed)
    return g, {f"gen_{k}": v for k, v in params.items()}


def timed(fn: Callable[[], Any]) -> tuple[Any, float, float]:
    gc.collect()
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0, _mem()[1]


def run_graph(name: str, methods: Sequence[str], runs: int, rho: float,
              seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cost: list[dict[str, Any]] = []
    (G, gen), dt, peak = timed(lambda: load_graph(name, seed))
    n, m = G.number_of_nodes(), G.number_of_edges()
    base = {"dataset": name, "n": n, "m": m}

    def add(stage: str, dt: float, peak: float, **extra: Any) -> None:
        cost.append({**base, "stage": stage, "time_s": dt, "peak_mb": peak, **extra})
        print(f"  [{name}] {stage}: {dt:.1f} с, пік {peak:.0f} МБ", flush=True)

    add("load", dt, peak, **gen)
    pg, dt, peak = timed(lambda: profile(G, seed=0))
    add("profile_G", dt, peak)
    theta_g, dt, peak = timed(lambda: pattern_params(G, seed=0))
    add("theta_G", dt, peak)

    def truth() -> tuple[Any, ...]:
        prof = get_profile(G, n_deg_bins=6)
        tri = local_triangles(prof.adj)
        t = pattern_estimates(prof.adj, np.arange(n), np.ones(n), prof.degree, tri)
        return prof, tri, t

    (prof6, tri, truth_g), dt, peak = timed(truth)
    add("truth_E13", dt, peak)
    index = {v: i for i, v in enumerate(prof6.csr.nodes)}
    if any(m_.startswith("pps") for m_ in methods):
        _, dt, peak = timed(lambda: get_profile(G, n_deg_bins=1))
        add("pps_profile", dt, peak)

    rows: list[dict[str, Any]] = []
    for method in methods:
        sampler = get_sampler(method)
        for run in range(runs):
            s = rb.run_seed(seed, run)
            S, dt, peak = timed(lambda sampler=sampler, s=s: sampler(G, rho, s))
            row: dict[str, Any] = {**base, "method": method, "rho": rho, "run": run,
                                   "seed": s, "time_s": dt, "peak_mb": peak,
                                   "n_nodes": S.number_of_nodes(),
                                   "n_edges": S.number_of_edges()}
            row.update(compare_profiles(pg, profile(S, seed=s)))
            theta_s = pattern_params(S, seed=s)
            row.update({f"dev_{p}": deviation(theta_s[p], theta_g[p], p) for p in PARAMS})
            idx = np.fromiter((index[v] for v in S.nodes()), dtype=np.int64, count=len(S))
            for est, w in (("naive", np.ones(len(idx))),
                           ("poststrat", 1.0 / stratified_pi(idx, prof6.strata))):
                e = pattern_estimates(prof6.adj, idx, w, prof6.degree, tri)
                row.update({f"{est}_{p}": deviation(e[p], truth_g[p], p)
                            for p in PATTERN_TARGETS})
            rows.append(row)
            print(f"  [{name}] {method} #{run}: {dt:.1f} с, D={row['D']:.3f}", flush=True)
            del S
    return cost, rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Метод × граф: час, D, частка відтворених параметрів θ, RMSE оцінок E13."""
    dev_cols = [f"dev_{p}" for p in PARAMS]
    out = df.copy()
    devs = out[dev_cols].abs()
    out["theta_reproduced"] = (devs <= STABLE_TOL).sum(axis=1) / devs.notna().sum(axis=1)
    out["theta_median_absdev"] = devs.median(axis=1)
    for est in ("naive", "poststrat"):
        cols = [f"{est}_{p}" for p in PATTERN_TARGETS]
        out[f"rmse_{est}"] = np.sqrt((out[cols] ** 2).mean(axis=1))
    g = out.groupby(["dataset", "method"])
    summ = g.agg(n=("n", "first"), m=("m", "first"), time_s=("time_s", "median"),
                 D=("D", "mean"), D_std=("D", "std"),
                 theta_reproduced=("theta_reproduced", "mean"),
                 theta_median_absdev=("theta_median_absdev", "mean"),
                 rmse_naive=("rmse_naive", "mean"),
                 rmse_poststrat=("rmse_poststrat", "mean")).reset_index()
    return summ.sort_values(["m", "dataset", "D"]).reset_index(drop=True)


def correction_cost(summ: pd.DataFrame) -> pd.DataFrame:
    """Витрати й виграш етапу 3: pps проти pps_nocorr для кожного графа."""
    rows = []
    for ds, g in summ.groupby("dataset"):
        by = g.set_index("method")
        for corr in ("pps", "pps_patterns"):
            if corr in by.index and "pps_nocorr" in by.index:
                a, b = by.loc[corr], by.loc["pps_nocorr"]
                rows.append({"dataset": ds, "m": a["m"], "method": corr,
                             "extra_time_s": a["time_s"] - b["time_s"],
                             "time_ratio": a["time_s"] / b["time_s"],
                             "D_gain": b["D"] - a["D"],
                             "theta_gain": a["theta_reproduced"] - b["theta_reproduced"]})
    return pd.DataFrame(rows)


def report(out: Path, verbose: bool = False) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(out)
    summ = summarize(df)
    corr = correction_cost(summ)
    tables = {"large_summary": summ, "large_correction": corr}
    cost_path = out.with_name("large_cost.csv")
    if cost_path.exists():
        cost = pd.read_csv(cost_path)
        tables["large_cost_wide"] = cost.pivot_table(index="stage", columns="dataset",
                                                     values="time_s", aggfunc="first")
    for name, t in tables.items():
        t.to_csv(out.with_name(f"{name}.csv"), index=name == "large_cost_wide")
        if verbose:
            print(f"\n{name}\n{t.round(3).to_string()}")
    return tables


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--graphs", nargs="+", default=list(DEFAULT_GRAPHS),
                    help="імена з data/raw / corpus.yaml або cm_pl-<n>")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--rho", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--resume", action="store_true", help="пропустити графи, наявні в CSV")
    ap.add_argument("--report", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
    args = parse_args(argv)
    if args.report:
        return report(args.out, verbose=True)
    cost_path = args.out.with_name("large_cost.csv")
    done: set[str] = set()
    if args.resume and args.out.exists():
        done = set(pd.read_csv(args.out)["dataset"])
    elif not args.resume:
        args.out.unlink(missing_ok=True)
        cost_path.unlink(missing_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for m_ in args.methods:
        get_sampler(m_)
    for name in args.graphs:
        if name in done:
            continue
        print(f"[{name}]", flush=True)
        cost, rows = run_graph(name, args.methods, args.runs, args.rho, args.seed)
        pd.DataFrame(cost).to_csv(cost_path, mode="a", header=not cost_path.exists(),
                                  index=False)
        pd.DataFrame(rows).to_csv(args.out, mode="a", header=not args.out.exists(),
                                  index=False)
        gc.collect()
    return report(args.out)


if __name__ == "__main__":
    main()
