"""E13: відновлення параметрів закономірностей G за поданням S (розширення E5).

Для кожної вибірки три оцінки параметрів γ, α, C_avg, r, μ:
    subgraph   — параметри самого індукованого підграфа S (як у E12; без поправок);
    naive      — локальні характеристики вузлів у G (d_i, t_i), без ваг (π ≡ const);
    poststrat  — те саме з вагами пост-стратифікації «спільнота × степінь» (E5).
«Істина» — та сама процедура на всіх вузлах G з одиничними вагами
(pps.estimation.pattern_estimates). Відхилення — pps.patterns.params.deviation.

    python -m pps.experiments.run_recovery --jobs 2
    python -m pps.experiments.run_recovery --report
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import yaml

from pps.data import load_edgelist
from pps.estimation import PATTERN_TARGETS, local_triangles, pattern_estimates, stratified_pi
from pps.experiments import run_baselines as rb
from pps.patterns.assort import degree_correlations
from pps.patterns.clustering_degree import hierarchy_exponent
from pps.patterns.params import deviation
from pps.patterns.powerlaw_fit import fit_power_law
from pps.samplers import BASELINES, get_sampler
from pps.samplers.pps import get_profile

TABLES = rb.ROOT / "results" / "tables"
DEFAULT_OUT = TABLES / "recovery.csv"
METHODS = (*BASELINES, "pps", "pps_patterns")
RHOS = (0.05, 0.10, 0.20)
ESTIMATORS = ("subgraph", "naive", "poststrat")
COLUMNS = ["dataset", "method", "rho", "run", "seed", "estimator", "param", "estimate",
           "truth", "dev"]

_STATE: dict[str, Any] = {}


def subgraph_params(S: nx.Graph) -> dict[str, float]:
    """Параметри індукованого підграфа (без інформації з G)."""
    deg = np.array([d for _, d in S.degree()])
    h = hierarchy_exponent(S)
    dc = degree_correlations(S)
    return {"gamma": fit_power_law(deg).gamma, "alpha": h["alpha"], "C_avg": h["C_avg"],
            "r": dc["r"], "mu": dc["mu"]}


def _init(G: nx.Graph, ctx: dict[str, Any]) -> None:
    _STATE.clear()
    _STATE.update(ctx, G=G, index={v: i for i, v in enumerate(G.nodes())})


def evaluate(method: str, rho: float, run: int) -> list[dict[str, Any]]:
    G, index = _STATE["G"], _STATE["index"]
    seed = rb.run_seed(_STATE["seed"], run)
    S = get_sampler(method)(G, rho, seed)
    idx = np.fromiter((index[v] for v in S.nodes()), dtype=np.int64, count=len(S))
    a, deg, tri, cells, truth = (_STATE[k] for k in ("a", "degree", "tri", "cells", "truth"))
    ests = {
        "subgraph": subgraph_params(S),
        "naive": pattern_estimates(a, idx, np.ones(len(idx)), deg, tri),
        "poststrat": pattern_estimates(a, idx, 1.0 / stratified_pi(idx, cells), deg, tri),
    }
    base = {"dataset": _STATE["dataset"], "method": method, "rho": rho, "run": run,
            "seed": seed}
    return [{**base, "estimator": e, "param": p, "estimate": ests[e][p], "truth": truth[p],
             "dev": deviation(ests[e][p], truth[p], p)}
            for e in ESTIMATORS for p in PATTERN_TARGETS]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Зсув (середнє dev) і RMSE за запусками."""
    g = df.groupby(["dataset", "method", "rho", "estimator", "param"])["dev"]
    return g.agg(bias="mean", rmse=lambda x: float(np.sqrt(np.nanmean(x**2))),
                 n="count").reset_index()


def report(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    summ = summarize(df)
    summ.to_csv(path.with_name("recovery_summary.csv"), index=False)
    rho = 0.1 if np.isclose(summ["rho"], 0.1).any() else summ["rho"].min()
    part = summ[np.isclose(summ["rho"], rho)]
    for ds, p in part.groupby("dataset"):
        print(f"\nE13 [{ds}], ρ = {rho:.0%}: RMSE відхилення параметра")
        print(p.pivot_table(index=["param", "estimator"], columns="method", values="rmse")
              .reindex(ESTIMATORS, level=1).round(3).to_string())
    print("\nE13: середній RMSE за датасетами, методами і ρ")
    print(summ.pivot_table(index="param", columns="estimator", values="rmse")
          [list(ESTIMATORS)].round(3).to_string())
    return summ


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=rb.DEFAULT_CONFIG)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--rhos", nargs="+", type=float, default=list(RHOS))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    args = parse_args(argv)
    if args.report:
        return report(args.out)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    datasets = args.datasets or cfg["datasets"]
    base_seed = int(cfg.get("seed", 0))
    for m in args.methods:
        get_sampler(m)
    tasks = [(m, r, k) for m in args.methods for r in args.rhos for k in range(args.runs)]
    expected = len(tasks) * len(ESTIMATORS) * len(PATTERN_TARGETS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.out.exists():
        df = pd.read_csv(args.out)
        sizes = df.groupby("dataset").size()
        done = set(sizes[sizes == expected].index)
        df[df["dataset"].isin(done)].to_csv(args.out, index=False)
        datasets = [d for d in datasets if d not in done]
        print(f"--resume: готові {sorted(done)}")
    elif not args.resume:
        args.out.unlink(missing_ok=True)
    for ds in datasets:
        t0 = time.perf_counter()
        G = load_edgelist(rb.dataset_path(ds))
        prof = get_profile(G, n_deg_bins=6)            # клітинки пост-стратифікації (E5)
        if prof.csr.nodes != list(G.nodes()):
            raise RuntimeError("порядок вузлів профілю не збігається з G.nodes()")
        a, deg = prof.adj, prof.degree
        tri = local_triangles(a)
        truth = pattern_estimates(a, np.arange(len(deg)), np.ones(len(deg)), deg, tri)
        ctx = {"dataset": ds, "seed": base_seed, "a": a, "degree": deg, "tri": tri,
               "cells": prof.strata, "truth": truth}
        print(f"[{ds}] істина {', '.join(f'{k}={v:.3g}' for k, v in truth.items())}; "
              f"{time.perf_counter() - t0:.1f} с; завдань {len(tasks)}", flush=True)
        if args.jobs > 1:
            with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(G, ctx)) as ex:
                _write(ex.map(evaluate, *zip(*tasks)), args.out, len(tasks), ds)
        else:
            _init(G, ctx)
            _write((evaluate(*t) for t in tasks), args.out, len(tasks), ds)
    return report(args.out)


def _write(results: Any, path: Path, total: int, ds: str) -> None:
    for i, rows in enumerate(results, 1):
        pd.DataFrame(rows, columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(),
                                                   index=False)
        if i % 20 == 0 or i == total:
            print(f"  [{ds}] {i}/{total}", flush=True)


if __name__ == "__main__":
    main()
