"""E8: масштабованість — час і пам'ять етапів методу залежно від розміру графа.

Для кожного графа (від ca-GrQc до com-DBLP / com-Youtube) і кожного запуску вимірюються:
    load            — читання списку ребер і найбільша компонента;
    stage1_profile  — етап 1 PPS (CSR, Лувен, кластеризація, страти);
    stage2_sample   — етап 2 (стратифіковане локальне зростання до ρ·m ребер);
    stage3_correct  — етап 3 (корекція за J);
    stage4_weights  — етап 4: клітинки пост-стратифікації + ваги 1/π;
    stage5_encode   — етап 5: CSR + різницеве кодування подання;
    patterns_params — шар 1: швидкі параметри закономірностей θ(G) (без нулів);
    baseline_<m>    — базові семплери (для порівняння часу).
Пам'ять — робочий набір процесу (psutil) після етапу і піковий робочий набір.
Емпірична складність — нахил log(час) від log(m) за графами (report).

    python -m pps.experiments.run_scalability --datasets ca-GrQc email-Enron cit-HepPh com-DBLP
    python -m pps.experiments.run_scalability --report
"""
from __future__ import annotations

import argparse
import gc
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from pps.compression import encode
from pps.corpus import load_corpus, load_entry
from pps.data import load_edgelist
from pps.estimation import stratified_pi
from pps.experiments import run_baselines as rb
from pps.patterns.params import pattern_params
from pps.samplers import get_sampler
from pps.samplers._common import edge_budget
from pps.samplers.pps.correction import correct
from pps.samplers.pps.profiling import build_profile
from pps.samplers.pps.stratified import stratified_sample

DEFAULT_OUT = rb.ROOT / "results" / "tables" / "scalability.csv"
FIGURE = rb.ROOT / "results" / "figures" / "e8_scalability.png"
BASELINES = ("random_node", "random_walk", "mhrw", "forest_fire")
STAGES = ("load", "stage1_profile", "stage2_sample", "stage3_correct", "stage4_weights",
          "stage5_encode", "patterns_params")


def _mem() -> tuple[float, float]:
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None) or getattr(info, "peak_rss", None) or info.rss
    return info.rss / 2**20, peak / 2**20


def timed(fn: Callable[[], Any]) -> tuple[Any, float, float, float]:
    gc.collect()
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    rss, peak = _mem()
    return out, dt, rss, peak


def load_any(name: str) -> Any:
    """Граф із data/raw: спершу як датасет E1–E8, інакше — як запис корпусу."""
    try:
        return load_edgelist(rb.dataset_path(name))
    except FileNotFoundError:
        entry = load_corpus(names=[name])[0]
        return load_entry(entry)[0]


def run_graph(name: str, rho: float, run: int, seed: int,
              baselines: Sequence[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    G, dt, rss, peak = timed(lambda: load_any(name))
    n, m = G.number_of_nodes(), G.number_of_edges()

    def add(stage: str, dt: float, rss: float, peak: float) -> None:
        rows.append({"dataset": name, "n": n, "m": m, "rho": rho, "run": run, "stage": stage,
                     "time_s": dt, "rss_mb": rss, "peak_mb": peak})

    add("load", dt, rss, peak)
    rng = np.random.default_rng(seed)
    target = edge_budget(m, rho)
    gp, dt, rss, peak = timed(lambda: build_profile(G, n_deg_bins=1, seed=0))
    add("stage1_profile", dt, rss, peak)
    grower, dt, rss, peak = timed(lambda: stratified_sample(gp, target, rng, mode="connected"))
    add("stage2_sample", dt, rss, peak)
    idx0 = np.asarray(grower.order, dtype=np.int64)
    (idx, _info), dt, rss, peak = timed(lambda: correct(gp, idx0, target, rng))
    add("stage3_correct", dt, rss, peak)

    def weights() -> np.ndarray:
        cells = build_profile(G, n_deg_bins=6, seed=0).strata
        return 1.0 / stratified_pi(idx, cells)

    _, dt, rss, peak = timed(weights)
    add("stage4_weights", dt, rss, peak)
    S = G.subgraph([gp.csr.nodes[i] for i in idx.tolist()]).copy()
    _, dt, rss, peak = timed(lambda: encode(S, "bfs"))
    add("stage5_encode", dt, rss, peak)
    _, dt, rss, peak = timed(lambda: pattern_params(G, seed=seed))
    add("patterns_params", dt, rss, peak)
    for b in baselines:
        _, dt, rss, peak = timed(lambda b=b: get_sampler(b)(G, rho, seed))
        add(f"baseline_{b}", dt, rss, peak)
    return rows


def complexity(df: pd.DataFrame) -> pd.DataFrame:
    """Нахил log(час) від log(m) для кожного етапу (емпірична складність O(m^b))."""
    rows = []
    for stage, part in df.groupby("stage"):
        g = part.groupby("m")["time_s"].median()
        g = g[g > 0]
        if len(g) >= 2:
            b, _ = np.polyfit(np.log(g.index.to_numpy(float)), np.log(g.to_numpy()), 1)
            rows.append({"stage": stage, "exponent_b": float(b), "graphs": len(g)})
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = [s for s in STAGES if s != "load"]
    # Референсна категорійна палітра, слоти 1–6 у фіксованому порядку етапів
    colors = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
    markers = ("o", "s", "^", "D", "v", "P")
    med = df.groupby(["stage", "m"])["time_s"].median().reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for st, c, mk in zip(stages, colors, markers):
        p = med[med["stage"] == st].sort_values("m")
        if len(p):
            ax.plot(p["m"], p["time_s"], color=c, marker=mk, markersize=5, linewidth=2,
                    label=st)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("m (ребер у G)")
    ax.set_ylabel("час, с (медіана за запусками)")
    ax.grid(color="#e6e6e6", linewidth=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def report(path: Path, fig: Path, verbose: bool = False) -> dict[str, pd.DataFrame]:
    """Зведення → scalability_time.csv, scalability_memory.csv, scalability_complexity.csv."""
    df = pd.read_csv(path)
    t = df.pivot_table(index="stage", columns="dataset", values="time_s", aggfunc="median")
    t = t[df.drop_duplicates("dataset").sort_values("m")["dataset"]]
    mem = df.groupby("dataset").agg(n=("n", "first"), m=("m", "first"),
                                    peak_mb=("peak_mb", "max")).reindex(t.columns)
    comp = complexity(df)
    t.to_csv(path.with_name("scalability_time.csv"))
    mem.to_csv(path.with_name("scalability_memory.csv"))
    comp.to_csv(path.with_name("scalability_complexity.csv"), index=False)
    plot(df, fig)
    if verbose:
        print(t.round(2).to_string(), mem.round(0).to_string(),
              comp.round(2).to_string(index=False), sep="\n\n")
    return {"time": t, "peak": mem, "complexity": comp}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+",
                    default=["ca-GrQc", "email-Enron", "cit-HepPh", "com-DBLP"])
    ap.add_argument("--rho", type=float, default=0.10)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--baselines", nargs="*", default=list(BASELINES))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fig", type=Path, default=FIGURE)
    ap.add_argument("--resume", action="store_true", help="пропустити графи, наявні в CSV")
    ap.add_argument("--report", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
    args = parse_args(argv)
    if args.report:
        return report(args.out, args.fig, verbose=True)
    done: set[str] = set()
    if args.resume and args.out.exists():
        done = set(pd.read_csv(args.out)["dataset"])
    elif args.out.exists():
        args.out.unlink()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        if name in done:
            continue
        rows: list[dict[str, Any]] = []
        for run in range(args.runs):
            rows += run_graph(name, args.rho, run, args.seed + run, args.baselines)
            print(f"[{name}] запуск {run}: "
                  f"{sum(r['time_s'] for r in rows if r['run'] == run):.1f} с", flush=True)
        pd.DataFrame(rows).to_csv(args.out, mode="a", header=not args.out.exists(),
                                  index=False)
        gc.collect()
    return report(args.out, args.fig)


if __name__ == "__main__":
    main()
