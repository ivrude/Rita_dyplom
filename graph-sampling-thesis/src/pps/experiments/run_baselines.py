"""Експеримент: базові семплери × датасети × ρ × запуски → results/tables/baselines.csv.

Приклади:
    python -m pps.experiments.run_baselines
    python -m pps.experiments.run_baselines --datasets ca-GrQc --runs 3 --jobs 4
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
import yaml

from pps.data import load_edgelist
from pps.metrics import PROPERTIES, Profile, compare_profiles, profile
from pps.samplers import SAMPLERS, Sampler, get_sampler

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
DEFAULT_OUT = ROOT / "results" / "tables" / "baselines.csv"
RAW = ROOT / "data" / "raw"

# Стан процесу-воркера (щоб не пересилати великий граф у кожному завданні)
_G: nx.Graph | None = None
_PG: Profile | None = None
_CTX: dict[str, Any] = {}


def columns(properties: Sequence[str]) -> list[str]:
    return (
        ["dataset", "method", "rho", "run", "seed"]
        + [f"d_{p}" for p in properties]
        + ["D", "n_nodes", "n_edges", "edge_ratio", "time_s"]
    )


def run_seed(base_seed: int, run: int) -> int:
    """Seed запуску; однаковий для всіх методів і ρ (спільні випадкові числа)."""
    return base_seed + run


def dataset_path(name: str) -> Path:
    for ext in (".txt.gz", ".txt"):
        p = RAW / f"{name}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Датасет {name} не знайдено в {RAW}; запустіть scripts/download_data.py"
    )


def _init_worker(G: nx.Graph, pg: Profile, ctx: dict[str, Any]) -> None:
    global _G, _PG, _CTX
    _G, _PG, _CTX = G, pg, ctx


def measure(sampler: Sampler, rho: float, seed: int) -> tuple[dict[str, Any], nx.Graph]:
    """Семплінг і порівняння з профілем G (стан воркера); повертає метрики та вибірку."""
    assert _G is not None and _PG is not None
    t0 = time.perf_counter()
    S = sampler(_G, rho, seed)
    elapsed = time.perf_counter() - t0
    ps = profile(S, _CTX["properties"], seed=seed)
    d = compare_profiles(_PG, ps, weights=_CTX["weights"], properties=_CTX["properties"])
    return {
        **d,
        "n_nodes": S.number_of_nodes(),
        "n_edges": S.number_of_edges(),
        "edge_ratio": S.number_of_edges() / max(1, _G.number_of_edges()),
        "time_s": elapsed,
    }, S


def evaluate(method: str, rho: float, run: int) -> dict[str, Any]:
    """Один запуск: семплінг, профіль вибірки, порівняння з профілем G."""
    seed = run_seed(_CTX["seed"], run)
    metrics, _ = measure(get_sampler(method), rho, seed)
    return {
        "dataset": _CTX["dataset"], "method": method, "rho": rho, "run": run, "seed": seed,
        **metrics,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--datasets", nargs="+", help="за замовчуванням — з конфігу")
    ap.add_argument("--methods", nargs="+", choices=sorted(SAMPLERS))
    ap.add_argument("--rhos", nargs="+", type=float)
    ap.add_argument("--runs", type=int, help="кількість запусків (n_runs у конфігу)")
    ap.add_argument("--jobs", type=int, default=1, help="кількість процесів")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Path:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    datasets = args.datasets or cfg["datasets"]
    methods = args.methods or cfg["methods"]
    rhos = args.rhos or cfg["sampling_fractions"]
    n_runs = args.runs or cfg["n_runs"]
    properties = list(cfg.get("properties") or PROPERTIES)
    weights = cfg.get("weights") or None
    base_seed = int(cfg.get("seed", 0))
    for m in methods:
        get_sampler(m)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(m, r, k) for m in methods for r in rhos for k in range(n_runs)]
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns(properties))
        writer.writeheader()
        for ds in datasets:
            t0 = time.perf_counter()
            G = load_edgelist(dataset_path(ds))
            pg = profile(G, properties, seed=base_seed)
            print(
                f"[{ds}] n={G.number_of_nodes()} m={G.number_of_edges()} "
                f"профіль G: {time.perf_counter() - t0:.1f} с; завдань: {len(tasks)}",
                flush=True,
            )
            ctx = {"dataset": ds, "seed": base_seed, "properties": properties,
                   "weights": weights}
            if args.jobs > 1:
                with ProcessPoolExecutor(
                    args.jobs, initializer=_init_worker, initargs=(G, pg, ctx)
                ) as ex:
                    results = ex.map(evaluate, *zip(*tasks))
                    _write(writer, fh, results, len(tasks), ds)
            else:
                _init_worker(G, pg, ctx)
                _write(writer, fh, (evaluate(*t) for t in tasks), len(tasks), ds)
    print(f"Збережено: {args.out}")
    return args.out


def _write(writer: csv.DictWriter, fh: Any, results: Any, total: int, ds: str) -> None:
    for i, row in enumerate(results, 1):
        writer.writerow(row)
        fh.flush()
        if i % 20 == 0 or i == total:
            print(f"  [{ds}] {i}/{total}", flush=True)


if __name__ == "__main__":
    main()
