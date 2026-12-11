"""E14: перевірка коректності виявлення закономірностей на графах із відомими властивостями.

Категорія даних (а) за відповіддю керівника: синтетичні графи, для яких наперед відомо,
чи має бути закономірність (pos) і чи її не має бути (neg) — таблиця TRUTH. Оцінюються
лише однозначні випадки; решта пар «клас × закономірність» у метрики не входить.

1) Корпус: pps.patterns.synthetic.VALIDATION_CLASSES × розміри × per_class графів →
   паспорт кожного графа (n_null=30, n_boot=50, n_sources=100) → validation_passports.csv
   (довга таблиця, кешується, --resume);
2) validation.csv — граф × закономірність: статус і очікування (pos / neg / –);
3) validation_summary.csv — для кожної закономірності, групи (pos / neg) і розміру:
   чутливість (частка accepted серед pos), специфічність (частка НЕ accepted серед neg),
   частка хибних відхилень (rejected серед pos), частки статусів, 95 % ДІ Вілсона.

Пороги рішень НЕ підбираються за цими результатами (інакше перевірка циклічна): низька
чутливість описується як обмеження методу. Для hierarchy позитивного контролю немає.

    python -m pps.experiments.run_validation --jobs 2 --resume
    python -m pps.experiments.run_validation --report
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from pps.patterns import passport, passport_frame
from pps.patterns.synthetic import (
    VALIDATION_CLASSES,
    SyntheticGraph,
    generate,
    synthetic_specs,
)

ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / "results" / "tables"
PASSPORTS_OUT = TABLES / "validation_passports.csv"

# Закономірність → (класи, де вона має бути; класи, де її не має бути)
TRUTH: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "heavy_tail": (("ba", "hk", "lfr", "cm_pl", "assort_pos", "assort_neg"), ("er", "ws")),
    "scale_free": (("cm_pl",), ("cm_ln", "er", "ws")),
    "small_world": (("ws",), ("er",)),
    "hierarchy": ((), ("er",)),
    "assortativity": (("assort_pos", "assort_neg"), ("er", "cm_pl")),
    "communities": (("lfr",), ("er", "ba", "cm_pl")),
    "core_periphery": (("cp",), ("er", "ws", "cm_pl")),
}
PATTERNS_E14: tuple[str, ...] = tuple(TRUTH)
STATUSES = ("accepted", "rejected", "inconclusive")


def expectation(cls: str, pattern: str) -> str:
    pos, neg = TRUTH[pattern]
    return "pos" if cls in pos else "neg" if cls in neg else "–"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % довірчий інтервал Вілсона для частки k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(max(0.0, mid - half)), float(min(1.0, mid + half))


# --- корпус ---

def validate_one(
    spec: SyntheticGraph, n_null: int, n_boot: int, n_sources: int
) -> tuple[pd.DataFrame, float]:
    t0 = time.perf_counter()
    G, params = generate(spec)
    res = passport(G, seed=spec.seed % 100_000, patterns=PATTERNS_E14, n_null=n_null,
                   n_boot=n_boot, n_sources=n_sources)
    frame = passport_frame(res, dataset=spec.name, cls=spec.cls, size=spec.n,
                           n=G.number_of_nodes(), m=G.number_of_edges(),
                           gen_params=";".join(f"{k}={v:.4g}" for k, v in params.items()))
    return frame, time.perf_counter() - t0


def build(
    specs: list[SyntheticGraph], out: Path, jobs: int, resume: bool,
    n_null: int, n_boot: int, n_sources: int,
) -> pd.DataFrame:
    done: set[str] = set()
    if resume and out.exists():
        done = set(pd.read_csv(out)["dataset"])
    elif out.exists():
        out.unlink()
    todo = [s for s in specs if s.name not in done]
    print(f"E14: {len(specs)} графів, лишилось {len(todo)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(i: int, frame: pd.DataFrame, elapsed: float, name: str) -> None:
        frame.to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"  {i}/{len(todo)} {name}: {elapsed:.0f} с", flush=True)

    task = (n_null, n_boot, n_sources)
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            futs = {ex.submit(validate_one, s, *task): s.name for s in todo}
            for i, f in enumerate(as_completed(futs), 1):
                save(i, *f.result(), futs[f])
    else:
        for i, s in enumerate(todo, 1):
            save(i, *validate_one(s, *task), s.name)
    frame = pd.read_csv(out)
    return frame[frame["dataset"].isin({s.name for s in specs})]


# --- аналіз ---

def verdicts(passports: pd.DataFrame) -> pd.DataFrame:
    """Довгі паспорти → граф × закономірність: cls, size, pattern, verdict, expected."""
    v = passports.drop_duplicates(["dataset", "pattern"])[
        ["dataset", "cls", "size", "pattern", "verdict"]].copy()
    v = v[v["pattern"].isin(PATTERNS_E14)]
    v["expected"] = [expectation(c, p) for c, p in zip(v["cls"], v["pattern"])]
    return v.reset_index(drop=True)


def summarize(v: pd.DataFrame) -> pd.DataFrame:
    """Чутливість / специфічність / хибні відхилення з ДІ Вілсона за закономірністю,
    групою (pos / neg) і розміром (size = 0 — усі розміри разом)."""
    rows = []
    judged = v[v["expected"] != "–"]
    for (pat, exp), grp in judged.groupby(["pattern", "expected"]):
        for size, g in [(0, grp), *grp.groupby("size")]:
            n = len(g)
            counts = {s: int((g["verdict"] == s).sum()) for s in STATUSES}
            row = {"pattern": pat, "expected": exp, "size": int(size), "n_graphs": n,
                   **{f"share_{s}": counts[s] / n for s in STATUSES}}
            if exp == "pos":
                k = counts["accepted"]
                row["metric"] = "sensitivity"
                row["false_reject"] = counts["rejected"] / n
            else:
                k = n - counts["accepted"]
                row["metric"] = "specificity"
                row["false_reject"] = float("nan")
            row["value"] = k / n
            row["ci_low"], row["ci_high"] = wilson(k, n)
            rows.append(row)
    order = {p: i for i, p in enumerate(PATTERNS_E14)}
    out = pd.DataFrame(rows)
    return out.sort_values(["pattern", "expected", "size"],
                           key=lambda s: s.map(order) if s.name == "pattern" else s,
                           ).reset_index(drop=True)


def status_by_class(v: pd.DataFrame) -> pd.DataFrame:
    """Розподіл статусів «клас × закономірність» (рядок вигляду A/R/I у відсотках)."""
    def fmt(g: pd.DataFrame) -> str:
        c = g["verdict"].value_counts(normalize=True)
        return "/".join(f"{100 * c.get(s, 0):.0f}" for s in STATUSES)

    t = v.groupby(["cls", "pattern"]).apply(fmt, include_groups=False).unstack("pattern")
    t = t[[p for p in PATTERNS_E14 if p in t.columns]]
    return t.reindex([c for c in VALIDATION_CLASSES if c in t.index])


def analyze(passports: pd.DataFrame, out_dir: Path) -> dict[str, pd.DataFrame]:
    v = verdicts(passports)
    tables = {"validation": v, "validation_summary": summarize(v),
              "validation_status": status_by_class(v)}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=name == "validation_status")
    return tables


def report(tables: dict[str, pd.DataFrame]) -> None:
    s = tables["validation_summary"]
    print("\nE14: чутливість (pos) і специфічність (neg), усі розміри")
    cols = ["pattern", "expected", "metric", "n_graphs", "value", "ci_low", "ci_high",
            "share_accepted", "share_rejected", "share_inconclusive"]
    print(s[s["size"] == 0][cols].round(3).to_string(index=False))
    print("\nЗа розмірами")
    print(s[s["size"] > 0][cols[:7] + ["size"]].round(3).to_string(index=False))
    print("\nСтатуси за класами (accepted/rejected/inconclusive, %)")
    print(tables["validation_status"].to_string())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-class", type=int, default=10, help="графів на клас і розмір")
    ap.add_argument("--sizes", nargs="+", type=int, default=[2000, 5000])
    ap.add_argument("--classes", nargs="+", default=list(VALIDATION_CLASSES),
                    choices=list(VALIDATION_CLASSES))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-null", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=50)
    ap.add_argument("--n-sources", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--passports-out", type=Path, default=PASSPORTS_OUT)
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report", action="store_true", help="лише аналіз наявних CSV")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
    args = parse_args(argv)
    specs = synthetic_specs(args.per_class, tuple(args.sizes), args.seed, tuple(args.classes))
    if args.report:
        passports = pd.read_csv(args.passports_out)
    else:
        passports = build(specs, args.passports_out, args.jobs, args.resume,
                          args.n_null, args.n_boot, args.n_sources)
    tables = analyze(passports, args.out_dir)
    if args.report:
        report(tables)
    return tables


if __name__ == "__main__":
    main()
