"""E12: стійкість закономірностей до зменшення графа (гіпотеза H2).

Для кожного датасету, методу, ρ і запуску: вибірка S → θ(S) (pps.patterns.params) →
відхилення від θ(G): S/G − 1 для масштабних параметрів, S − G для знакових (α, r, μ, R).
Результат — results/tables/stability.csv (довга таблиця), криві θ(ρ) —
stability_curves.csv, класи стійкості — stability_classes.csv, графіки —
results/figures/e12_<датасет>.png.

Клас (датасет × метод × параметр):
    stable       — |середнє відхилення| ≤ tol при всіх ρ ≥ 10 %;
    predictable  — не stable, але середнє відхилення лінійне від log ρ (R² ≥ 0.8) і розкид
                   між запусками малий (медіанний CV ≤ 0.5) → виправляється поправкою;
    unstable     — інакше.

    python -m pps.experiments.run_stability --jobs 2
    python -m pps.experiments.run_stability --report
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
from pps.experiments import run_baselines as rb
from pps.patterns.params import PARAMS, SIGNED, deviation, pattern_params
from pps.samplers import BASELINES, get_sampler

TABLES = rb.ROOT / "results" / "tables"
FIGURES = rb.ROOT / "results" / "figures"
DEFAULT_OUT = TABLES / "stability.csv"
METHODS = (*BASELINES, "pps", "pps_patterns")
RHOS = (0.05, 0.10, 0.20, 0.30)
TOL_RATIO, TOL_SIGNED = 0.10, 0.05
COLUMNS = ["dataset", "method", "rho", "run", "seed", "param", "theta_S", "theta_G", "dev",
           "n_S", "m_S", "time_s"]
PLOT_PARAMS = ("gamma", "C_avg", "alpha", "r", "Q", "k_max_norm", "L", "eff_diameter")
# Референсна категорійна палітра, слоти 1–7 у фіксованому порядку методів
METHOD_STYLE = {
    "random_node": ("#257de0", "o"), "random_edge": ("#f47230", "s"),
    "random_walk": ("#00b894", "^"), "mhrw": ("#f2a600", "D"),
    "forest_fire": ("#ee7fac", "v"), "pps": ("#008a17", "P"),
    "pps_patterns": ("#6a4ce2", "X"),
}

_G: nx.Graph | None = None
_CTX: dict[str, Any] = {}


def _init(G: nx.Graph, ctx: dict[str, Any]) -> None:
    global _G, _CTX
    _G, _CTX = G, ctx


def evaluate(method: str, rho: float, run: int) -> list[dict[str, Any]]:
    assert _G is not None
    seed = rb.run_seed(_CTX["seed"], run)
    t0 = time.perf_counter()
    S = get_sampler(method)(_G, rho, seed)
    theta = pattern_params(S, seed=seed)
    elapsed = time.perf_counter() - t0
    tg = _CTX["theta_G"]
    return [{"dataset": _CTX["dataset"], "method": method, "rho": rho, "run": run,
             "seed": seed, "param": p, "theta_S": theta[p], "theta_G": tg[p],
             "dev": deviation(theta[p], tg[p], p), "n_S": S.number_of_nodes(),
             "m_S": S.number_of_edges(), "time_s": elapsed} for p in PARAMS]


# --- аналіз ---

def curves(df: pd.DataFrame) -> pd.DataFrame:
    """Середнє й стандартне відхилення dev за запусками для кожного ρ."""
    g = df.groupby(["dataset", "method", "param", "rho"])["dev"]
    return g.agg(mean="mean", std="std", n="count").reset_index()


def classify_curve(rhos: np.ndarray, mean: np.ndarray, std: np.ndarray, param: str) -> str:
    ok = np.isfinite(mean)
    if ok.sum() < 2:
        return "unstable"
    rhos, mean, std = rhos[ok], mean[ok], std[ok]
    tol = TOL_SIGNED if param in SIGNED else TOL_RATIO
    big = rhos >= 0.1 - 1e-9
    if big.any() and np.all(np.abs(mean[big]) <= tol):
        return "stable"
    if len(rhos) >= 3:
        x = np.log(rhos)
        slope, icept = np.polyfit(x, mean, 1)
        resid = mean - (slope * x + icept)
        ss_tot = float(np.sum((mean - mean.mean()) ** 2))
        r2 = 1 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            cv = np.nanmedian(np.where(np.abs(mean) > 0, std / np.abs(mean), np.inf))
        if r2 >= 0.8 and cv <= 0.5:
            return "predictable"
    return "unstable"


def stability_classes(cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, method, param), part in cur.groupby(["dataset", "method", "param"]):
        part = part.sort_values("rho")
        cls = classify_curve(part["rho"].to_numpy(), part["mean"].to_numpy(),
                             part["std"].fillna(0).to_numpy(), param)
        at10 = part.loc[np.isclose(part["rho"], 0.1), "mean"]
        rows.append({"dataset": ds, "method": method, "param": param, "class": cls,
                     "dev_at_10": float(at10.iloc[0]) if len(at10) else np.nan})
    return pd.DataFrame(rows)


def plot_dataset(cur: pd.DataFrame, dataset: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    part = cur[cur["dataset"] == dataset]
    params = [p for p in PLOT_PARAMS if p in set(part["param"])]
    if not params:
        return
    cols = 4
    rows = int(np.ceil(len(params) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.5 * rows), dpi=150,
                             squeeze=False)
    for ax, p in zip(axes.ravel(), params):
        for method, (color, marker) in METHOD_STYLE.items():
            c = part[(part["param"] == p) & (part["method"] == method)].sort_values("rho")
            if c.empty:
                continue
            ax.plot(c["rho"] * 100, c["mean"], color=color, marker=marker, markersize=4,
                    linewidth=1.6, label=method)
        ax.axhline(0, color="#9c9c9c", linewidth=0.8, linestyle="--")
        ax.set_title(f"{p} ({'S − G' if p in SIGNED else 'S/G − 1'})", fontsize=9)
        ax.set_xlabel("ρ, %", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(color="#e6e6e6", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.ravel()[len(params):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
               fontsize=8)
    fig.suptitle(f"E12: відхилення параметрів закономірностей у поданні — {dataset}",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def h3_table(df: pd.DataFrame, a: str = "pps", b: str = "pps_patterns") -> pd.DataFrame:
    """H3: |dev| методу b проти a на тих самих seed — медіани і парний тест Вілкоксона."""
    from scipy.stats import wilcoxon

    keys = ["dataset", "rho", "run", "param"]
    pa = df[df["method"] == a].set_index(keys)["dev"].abs()
    pb = df[df["method"] == b].set_index(keys)["dev"].abs()
    both = pd.concat([pa.rename(a), pb.rename(b)], axis=1).dropna().reset_index()
    rows = []
    for (ds, param), part in both.groupby(["dataset", "param"]):
        diff = part[b] - part[a]
        p = float(wilcoxon(part[b], part[a]).pvalue) if (diff != 0).any() else 1.0
        rows.append({"dataset": ds, "param": param, f"median_{a}": part[a].median(),
                     f"median_{b}": part[b].median(), "p_wilcoxon": p, "n": len(part)})
    return pd.DataFrame(rows)


def report(path: Path, out_dir: Path, fig_dir: Path) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(path)
    cur = curves(df)
    cls = stability_classes(cur)
    cur.to_csv(out_dir / "stability_curves.csv", index=False)
    cls.to_csv(out_dir / "stability_classes.csv", index=False)
    for ds in cur["dataset"].unique():
        plot_dataset(cur, ds, fig_dir / f"e12_{ds}.png")
    short = {"stable": "S", "predictable": "P", "unstable": "U"}
    for ds, part in cls.groupby("dataset"):
        print(f"\nE12 [{ds}]: класи стійкості (S — stable, P — predictable, U — unstable)")
        print(part.assign(c=part["class"].map(short))
              .pivot(index="param", columns="method", values="c").to_string())
    summary = (cls.groupby(["param", "class"]).size().unstack(fill_value=0)
               .reindex(columns=["stable", "predictable", "unstable"], fill_value=0))
    print("\nE12: кількість (датасет × метод) за класами")
    print(summary.to_string())
    out = {"curves": cur, "classes": cls, "summary": summary}
    if {"pps", "pps_patterns"} <= set(df["method"]):
        h3 = h3_table(df)
        h3.to_csv(out_dir / "stability_h3.csv", index=False)
        print("\nH3: медіана |відхилення|, pps проти pps_patterns (парний Вілкоксон)")
        print(h3.round(4).to_string(index=False))
        out["h3"] = h3
    return out


def complete_datasets(path: Path, expected: int) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    sizes = df.groupby("dataset").size()
    return set(sizes[sizes == expected].index)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=rb.DEFAULT_CONFIG)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--rhos", nargs="+", type=float, default=list(RHOS))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fig-dir", type=Path, default=FIGURES)
    ap.add_argument("--resume", action="store_true", help="пропустити повні датасети")
    ap.add_argument("--report", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
    args = parse_args(argv)
    out_dir = args.out.parent
    if args.report:
        return report(args.out, out_dir, args.fig_dir)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    datasets = args.datasets or cfg["datasets"]
    base_seed = int(cfg.get("seed", 0))
    for m in args.methods:
        get_sampler(m)
    tasks = [(m, r, k) for m in args.methods for r in args.rhos for k in range(args.runs)]
    expected = len(tasks) * len(PARAMS)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        done = complete_datasets(args.out, expected)
        if args.out.exists():
            df = pd.read_csv(args.out)
            df[df["dataset"].isin(done)].to_csv(args.out, index=False)
        datasets = [d for d in datasets if d not in done]
        print(f"--resume: готові {sorted(done)}")
    else:
        args.out.unlink(missing_ok=True)
    for ds in datasets:
        t0 = time.perf_counter()
        G = load_edgelist(rb.dataset_path(ds))
        ctx = {"dataset": ds, "seed": base_seed, "theta_G": pattern_params(G, base_seed)}
        print(f"[{ds}] θ(G): {time.perf_counter() - t0:.1f} с; завдань: {len(tasks)}",
              flush=True)
        if args.jobs > 1:
            with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(G, ctx)) as ex:
                _write(ex.map(evaluate, *zip(*tasks)), args.out, len(tasks), ds)
        else:
            _init(G, ctx)
            _write((evaluate(*t) for t in tasks), args.out, len(tasks), ds)
    return report(args.out, out_dir, args.fig_dir)


def _write(results: Any, path: Path, total: int, ds: str) -> None:
    for i, rows in enumerate(results, 1):
        pd.DataFrame(rows, columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(),
                                                   index=False)
        if i % 20 == 0 or i == total:
            print(f"  [{ds}] {i}/{total}", flush=True)


if __name__ == "__main__":
    main()
