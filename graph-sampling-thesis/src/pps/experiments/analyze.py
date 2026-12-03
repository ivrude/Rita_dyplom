"""Аналіз E1–E3: зведені таблиці та парні тести PPS проти найкращого базового методу.

    python -m pps.experiments.analyze
    python -m pps.experiments.analyze --method pps_nocorr

Виходи в results/tables: summary.csv (середнє, std, 95 % ДІ для D і d_k) та
<method>_vs_best.csv (для кожного датасету та ρ: найкращий базовий метод за середнім D,
різниця, p-значення тесту Вілкоксона за парами (dataset, rho, run) та p з поправкою Холма).
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from pps.samplers import BASELINES

ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / "results" / "tables"


def metric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("d_")] + ["D"]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Середнє, std і півширина 95 % ДІ (нормальне наближення) для кожної метрики."""
    cols = metric_columns(df)
    g = df.groupby(["dataset", "method", "rho"])[cols]
    mean, std, n = g.mean(), g.std(ddof=1).fillna(0.0), g.count()
    ci = 1.96 * std / np.sqrt(n)
    out = pd.concat({"mean": mean, "std": std, "ci95": ci}, axis=1)
    out.columns = [f"{metric}_{stat}" for stat, metric in out.columns]
    return out.reset_index()


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Поправка Холма–Бонферроні (монотонна, обрізана до 1)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    k = len(p)
    adj = np.empty(k)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (k - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def compare_to_best(
    df: pd.DataFrame, method: str = "pps", baselines: Sequence[str] = BASELINES
) -> pd.DataFrame:
    rows = []
    for (ds, rho), part in df.groupby(["dataset", "rho"]):
        means = part.groupby("method")["D"].mean()
        base = means[means.index.isin(baselines)]
        if method not in means or base.empty:
            continue
        best = str(base.idxmin())
        a = part[part.method == method].set_index("run")["D"]
        b = part[part.method == best].set_index("run")["D"]
        common = a.index.intersection(b.index)
        diff = a[common] - b[common]
        p = 1.0 if len(common) < 2 or np.allclose(diff, 0) else float(wilcoxon(diff).pvalue)
        rows.append({
            "dataset": ds, "rho": rho, "method": method, "best_baseline": best,
            "D_method": a[common].mean(), "D_best": b[common].mean(),
            "delta": diff.mean(), "n_pairs": len(common), "p": p,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out["p"])
        out["verdict"] = np.where(
            out["p_holm"] >= 0.05, "≈", np.where(out["delta"] < 0, "краще", "гірше")
        )
    return out


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", nargs="+", type=Path,
                    default=[TABLES / "baselines.csv", TABLES / "pps.csv"])
    ap.add_argument("--method", default="pps")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args(argv)

    df = pd.concat([pd.read_csv(p) for p in args.inputs], ignore_index=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summarize(df).to_csv(args.out_dir / "summary.csv", index=False)
    cmp = compare_to_best(df, args.method)
    cmp.to_csv(args.out_dir / f"{args.method}_vs_best.csv", index=False)

    pd.set_option("display.width", 200)
    print(df.pivot_table(index=["dataset", "method"], columns="rho", values="D").round(3))
    print()
    print(cmp.round(4).to_string(index=False))
    return cmp


if __name__ == "__main__":
    main()
