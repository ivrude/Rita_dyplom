"""E5: точність оцінювачів Горвіца–Томпсона → results/tables/estimators.csv.

Для кожного методу й ρ:
1) R пробних запусків (seed 10000+r) → частоти включення вузлів → емпіричні π;
2) 20 оцінюваних запусків (seed 42+run, як у E1–E3); для кожної вибірки — оцінки
   n, m, середнього степеня, трикутників і розподілу степенів з π трьох типів
   (naive / design / empirical, див. pps.estimation).

    python -m pps.experiments.run_estimators --jobs 3
    python -m pps.experiments.run_estimators --report       # лише таблиці з наявного CSV
"""
from __future__ import annotations

import argparse
import csv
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
from pps.estimation import (
    PI_TYPES,
    TARGETS,
    design_pi,
    empirical_pi,
    has_design,
    ht_estimates,
    inclusion_counts,
    local_triangles,
    naive_pi,
    stratified_pi,
    true_values,
)
from pps.experiments import run_baselines as rb
from pps.samplers import get_sampler
from pps.samplers.pps import get_profile

DEFAULT_OUT = rb.ROOT / "results" / "tables" / "estimators.csv"
METHODS = ("random_node", "random_edge", "random_walk", "mhrw", "forest_fire", "pps")
RHOS = (0.05, 0.10, 0.20)
PILOT_SEED = 10_000

_G: nx.Graph | None = None
_INDEX: dict[Any, int] = {}


def _init(G: nx.Graph) -> None:
    global _G, _INDEX
    _G = G
    _INDEX = {v: i for i, v in enumerate(G.nodes())}


def sample_idx(method: str, rho: float, seed: int) -> np.ndarray:
    """Позиції (у порядку G.nodes()) вузлів вибірки методу method."""
    assert _G is not None
    S = get_sampler(method)(_G, rho, seed)
    return np.fromiter((_INDEX[v] for v in S.nodes()), dtype=np.int64, count=len(S))


def columns() -> list[str]:
    return (
        ["dataset", "method", "rho", "run", "seed", "pi", "n_S"]
        + [f"est_{t}" for t in TARGETS] + [f"err_{t}" for t in TARGETS] + ["ks_degree"]
    )


def estimate_rows(
    a: Any, degree: np.ndarray, tri: np.ndarray, m: int, strata: np.ndarray,
    cells: np.ndarray, truth: dict[str, float],
    method: str, rho: float, idx: np.ndarray, counts: np.ndarray, n_pilot: int,
) -> list[dict[str, Any]]:
    """Рядки CSV для однієї вибірки: по одному на кожен доступний тип π."""
    pis = {
        "naive": naive_pi(len(idx), rho),
        "design": design_pi(method, idx, degree, m, rho, strata),
        "poststrat": stratified_pi(idx, cells),
        "empirical": empirical_pi(counts, n_pilot, idx) if n_pilot else None,
    }
    rows = []
    for name in PI_TYPES:
        pi = pis[name]
        if pi is None:
            continue
        est = ht_estimates(a, idx, pi, degree, tri)
        rows.append({
            "method": method, "rho": rho, "pi": name, "n_S": len(idx),
            **{f"est_{t}": est[t] for t in TARGETS},
            **{f"err_{t}": est[t] / truth[t] - 1.0 if truth[t] else np.nan for t in TARGETS},
            "ks_degree": est["ks_degree"],
        })
    return rows


def run_dataset(
    ds: str, writer: csv.DictWriter, fh: Any, methods: Sequence[str], rhos: Sequence[float],
    runs: int, n_pilot: int, base_seed: int, jobs: int,
) -> None:
    t0 = time.perf_counter()
    G = load_edgelist(rb.dataset_path(ds))
    gp = get_profile(G, n_deg_bins=1)          # страти семплера pps (лише спільноти)
    cells = get_profile(G, n_deg_bins=6).strata  # клітинки пост-стратифікації
    if gp.csr.nodes != list(G.nodes()):
        raise RuntimeError("порядок вузлів профілю не збігається з G.nodes()")
    a, degree, m = gp.adj, gp.degree, gp.m
    truth = true_values(a)
    tri = local_triangles(a)
    print(f"[{ds}] n={G.number_of_nodes()} m={m} T={truth['triangles']:.0f}; "
          f"підготовка {time.perf_counter() - t0:.1f} с", flush=True)

    pilot = [(me, r, PILOT_SEED + k) for me in methods for r in rhos for k in range(n_pilot)]
    evals = [(me, r, base_seed + k) for me in methods for r in rhos for k in range(runs)]
    tasks = pilot + evals
    ex = ProcessPoolExecutor(jobs, initializer=_init, initargs=(G,)) if jobs > 1 else None
    if ex is None:
        _init(G)
    try:
        it = ex.map(sample_idx, *zip(*tasks), chunksize=4) if ex else (
            sample_idx(*t) for t in tasks)
        counts: dict[tuple[str, float], np.ndarray] = {}
        pending: dict[tuple[str, float], list[np.ndarray]] = {}
        for i, ((me, r, seed), idx) in enumerate(zip(tasks, it), 1):
            if i <= len(pilot):
                pending.setdefault((me, r), []).append(idx)
                if len(pending[(me, r)]) == n_pilot:
                    counts[(me, r)] = inclusion_counts(pending.pop((me, r)), len(degree))
            else:
                c = counts.get((me, r), np.zeros(len(degree), dtype=np.int64))
                rows = estimate_rows(a, degree, tri, m, gp.strata, cells, truth, me, r, idx,
                                     c, n_pilot)
                for row in rows:
                    writer.writerow({"dataset": ds, "run": seed - base_seed, "seed": seed,
                                     **row})
                fh.flush()
            if i % 50 == 0 or i == len(tasks):
                print(f"  [{ds}] {i}/{len(tasks)} ({time.perf_counter() - t0:.0f} с)",
                      flush=True)
    finally:
        if ex is not None:
            ex.shutdown()


def report(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Відносний зсув, відносний RMSE (за запусками) і середній KS для кожної конфігурації."""
    key = ["dataset", "method", "rho", "pi"]
    g = df.groupby(key)
    out = {}
    for t in TARGETS:
        e = df[f"err_{t}"]
        out[f"bias_{t}"] = g[f"err_{t}"].mean()
        out[f"rmse_{t}"] = np.sqrt((e**2).groupby([df[k] for k in key]).mean())
    out["ks_degree"] = g["ks_degree"].mean()
    return {"long": pd.DataFrame(out).reset_index()}


def complete_datasets(path: Path, expected: int) -> set[str]:
    """Датасети з повним набором рядків; рядки неповних датасетів видаляються з файлу."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    df = pd.read_csv(path)
    sizes = df.groupby("dataset").size()
    done = {str(d) for d, k in sizes.items() if k == expected}
    if len(done) < len(sizes):
        df[df.dataset.astype(str).isin(done)].to_csv(path, index=False)
    return done


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=rb.DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--rhos", nargs="+", type=float, default=list(RHOS))
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--pilot", type=int, default=100, help="кількість пробних запусків R")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--resume", action="store_true",
                    help="дописувати в --out, пропускаючи вже пораховані датасети")
    ap.add_argument("--report", action="store_true", help="лише вивести таблиці з --out")
    args = ap.parse_args(argv)

    if not args.report:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        datasets = args.datasets or cfg["datasets"]
        for me in args.methods:
            get_sampler(me)
        base_seed = int(cfg.get("seed", 0))
        done: set[str] = set()
        if args.resume:
            n_pi = sum(len(PI_TYPES) - (not has_design(me)) - (args.pilot == 0)
                       for me in args.methods)
            expected = n_pi * len(args.rhos) * args.runs
            done = complete_datasets(args.out, expected)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a" if done else "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns())
            if not done:
                writer.writeheader()
            for ds in datasets:
                if ds in done:
                    print(f"[{ds}] уже пораховано", flush=True)
                    continue
                run_dataset(ds, writer, fh, args.methods, args.rhos, args.runs, args.pilot,
                            base_seed, args.jobs)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    long = report(pd.read_csv(args.out))["long"]
    cols = ["rmse_n", "rmse_mean_degree", "rmse_triangles", "rmse_avg_clustering",
            "ks_degree"]
    print(long.pivot_table(index=["method", "pi"], columns=["dataset"], values=cols)
          .round(3).to_string())
    return args.out


if __name__ == "__main__":
    main()
