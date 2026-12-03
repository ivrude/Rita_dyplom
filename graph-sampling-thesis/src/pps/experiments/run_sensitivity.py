"""E4: чутливість PPS до параметрів і ваг λ → results/tables/sensitivity.csv.

Параметри змінюються по одному навколо значень за замовчуванням (one-at-a-time).
Seed запусків — від 1000 (не перетинаються з seed 42–61 з E1–E3 і з seed 42–43,
на яких підбирався tournament), тож E4 перевіряє, чи не «підігнано» параметри.

    python -m pps.experiments.run_sensitivity --jobs 4
    python -m pps.experiments.run_sensitivity --report      # лише таблиці з наявного CSV
    python -m pps.experiments.run_sensitivity --resume      # дорахувати відсутні запуски
"""
from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from pps.data import load_edgelist
from pps.experiments import run_baselines as rb
from pps.metrics import PROPERTIES, profile
from pps.samplers.pps import pps

DEFAULT_OUT = rb.ROOT / "results" / "tables" / "sensitivity.csv"
SEED_BASE = 1000
RHOS = (0.05, 0.10, 0.20)

DEFAULTS = {"tournament": 3, "min_comm_size": 20, "n_iter": 600}


def _point(param: str, value: Any) -> tuple[str, str, dict[str, Any]]:
    """Точка сітки; значення за замовчуванням — порожні kwargs і позначка "*"."""
    if value == DEFAULTS[param]:
        return param, f"{value}*", {}
    return param, str(value), {param: value}


# (параметр, підпис значення, kwargs для pps); значення за замовчуванням позначено "*"
GRID: list[tuple[str, str, dict[str, Any]]] = [
    *[_point("tournament", k) for k in (1, 2, 3, 5, 10)],
    *[_point("min_comm_size", v) for v in (5, 20, 100)],
    ("min_comm_size", "∞ (1 страта)", {"min_comm_size": 10**9}),
    *[_point("n_iter", v) for v in (0, 150, 600, 1200)],
    ("weights", "рівні: deg+clust+strata*", {}),
    ("weights", "лише degree", {"weights": {"degree": 1.0}}),
    ("weights", "лише clustering", {"weights": {"clustering": 1.0}}),
    ("weights", "лише strata", {"weights": {"strata": 1.0}}),
    ("weights", "deg+clust (без strata)", {"weights": {"degree": 1.0, "clustering": 1.0}}),
    ("weights", "рівні + kcore",
     {"properties": ("degree", "clustering", "strata", "kcore")}),
]


def unique_configs() -> list[dict[str, Any]]:
    """Унікальні набори kwargs (конфігурація за замовчуванням повторюється в кожній групі)."""
    seen: dict[str, dict[str, Any]] = {}
    for _, _, kw in GRID:
        seen.setdefault(repr(sorted(kw.items())), kw)
    return list(seen.values())


def columns(properties: Sequence[str]) -> list[str]:
    return (
        ["dataset", "config", "rho", "run", "seed"]
        + [f"d_{p}" for p in properties]
        + ["D", "n_nodes", "n_edges", "edge_ratio", "time_s", "j_initial", "j_final"]
    )


def evaluate(config: int, rho: float, run: int) -> dict[str, Any]:
    kw = unique_configs()[config]
    seed = SEED_BASE + run
    metrics, S = rb.measure(partial(pps, **kw), rho, seed)
    info = S.graph.get("pps", {})
    return {
        "dataset": rb._CTX["dataset"], "config": config, "rho": rho, "run": run, "seed": seed,
        **metrics, "j_initial": info.get("j_initial"), "j_final": info.get("j_final"),
    }


def expand(df: pd.DataFrame) -> pd.DataFrame:
    """Розгортає рядки за унікальними конфігураціями в рядки (param, value) сітки GRID."""
    keys = [repr(sorted(kw.items())) for kw in unique_configs()]
    parts = []
    for param, label, kw in GRID:
        cfg = keys.index(repr(sorted(kw.items())))
        part = df[df.config == cfg].copy()
        part.insert(1, "param", param)
        part.insert(2, "value", label)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def report(df: pd.DataFrame) -> pd.DataFrame:
    """Середнє D за запусками й ρ для кожного (параметр, значення) × датасет."""
    e = expand(df)
    order = {(p, v): i for i, (p, v, _) in enumerate(GRID)}
    t = e.pivot_table(index=["param", "value"], columns="dataset", values="D", aggfunc="mean")
    t["середнє"] = t.mean(axis=1)
    t = t.iloc[sorted(range(len(t)), key=lambda i: order[t.index[i]])]
    return t


def completed(path: Path) -> set[tuple[str, int, float, int]]:
    """Ключі (dataset, config, rho, run) уже записаних запусків; порожньо, якщо файлу немає."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    df = pd.read_csv(path)
    return {(str(d), int(c), float(r), int(k))
            for d, c, r, k in zip(df.dataset, df.config, df.rho, df.run)}


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=rb.DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--rhos", nargs="+", type=float, default=list(RHOS))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--report", action="store_true", help="лише вивести таблиці з --out")
    ap.add_argument("--resume", action="store_true",
                    help="не перезаписувати --out, а дописати лише відсутні запуски")
    args = ap.parse_args(argv)

    if not args.report:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        datasets = args.datasets or cfg["datasets"]
        properties = list(cfg.get("properties") or PROPERTIES)
        base_seed = int(cfg.get("seed", 0))     # профіль G — як в E1–E3
        n_cfg = len(unique_configs())
        all_tasks = [(c, r, k) for c in range(n_cfg) for r in args.rhos for k in range(args.runs)]
        done = completed(args.out) if args.resume else set()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a" if done else "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns(properties))
            if not done:
                writer.writeheader()
            for ds in datasets:
                tasks = [t for t in all_tasks if (ds, *t) not in done]
                if not tasks:
                    print(f"[{ds}] усі запуски вже є", flush=True)
                    continue
                t0 = time.perf_counter()
                G = load_edgelist(rb.dataset_path(ds))
                pg = profile(G, properties, seed=base_seed)
                print(f"[{ds}] профіль G: {time.perf_counter() - t0:.1f} с; "
                      f"завдань: {len(tasks)}", flush=True)
                ctx = {"dataset": ds, "seed": base_seed, "properties": properties,
                       "weights": cfg.get("weights") or None}
                if args.jobs > 1:
                    with ProcessPoolExecutor(
                        args.jobs, initializer=rb._init_worker, initargs=(G, pg, ctx)
                    ) as ex:
                        rb._write(writer, fh, ex.map(evaluate, *zip(*tasks)), len(tasks), ds)
                else:
                    rb._init_worker(G, pg, ctx)
                    rb._write(writer, fh, (evaluate(*t) for t in tasks), len(tasks), ds)

    pd.set_option("display.width", 200)
    print(report(pd.read_csv(args.out)).round(3))
    return args.out


if __name__ == "__main__":
    main()
