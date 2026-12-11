"""E9–E10: паспорти закономірностей графів корпусу і z-оцінки відносно нульових моделей.

Для кожного графа configs/corpus.yaml:
- E10: n_null реалізацій кожної нульової моделі (edge_swap, configuration) →
  z-оцінки C, C_avg, r, Q, k_max, cp_corr → results/tables/nulls.csv;
- E9: паспорт Π(G) (pps.patterns.passport; z-оцінки — з першої нульової моделі) →
  results/tables/patterns.csv (довга таблиця: dataset, domain, pattern, verdict, param,
  value, ci_low, ci_high).

    python -m pps.experiments.run_patterns --jobs 2
    python -m pps.experiments.run_patterns --datasets ca-GrQc --n-null 10 --n-boot 20
    python -m pps.experiments.run_patterns --report        # лише таблиці з наявних CSV
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from pps.corpus import DEFAULT_CORPUS, CorpusEntry, load_corpus, load_entry
from pps.patterns import NULL_MODELS, passport, passport_frame, verdict_table
from pps.patterns.nulls import null_ensemble_stats, zscores
from pps.patterns.stats import basic_stats

ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / "results" / "tables"
DEFAULT_OUT = TABLES / "patterns.csv"
DEFAULT_NULLS = TABLES / "nulls.csv"
NULL_COLUMNS = ["dataset", "domain", "model", "n_null", "stat", "observed", "null_mean",
                "null_std", "z"]


def run_one(
    entry: CorpusEntry, seed: int, models: Sequence[str], n_null: int, n_boot: int,
    n_sources: int,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Паспорт і нульові моделі одного графа; повертає (паспорт, z-оцінки, час, с)."""
    t0 = time.perf_counter()
    G, node_time = load_entry(entry)
    observed = basic_stats(G, seed)
    null_rows: list[dict[str, Any]] = []
    first_z: dict[str, dict[str, float]] | None = None
    for model in models:
        z = zscores(observed, null_ensemble_stats(G, basic_stats, model, n_null, seed))
        first_z = first_z if first_z is not None else z
        null_rows += [{"dataset": entry.name, "domain": entry.domain, "model": model,
                       "n_null": n_null, "stat": k, **v} for k, v in z.items()]
    res = passport(G, seed=seed, null_z=first_z, n_null=n_null, n_boot=n_boot,
                   n_sources=n_sources, node_time=node_time)
    frame = passport_frame(res, dataset=entry.name, domain=entry.domain,
                           n=G.number_of_nodes(), m=G.number_of_edges())
    return frame, pd.DataFrame(null_rows, columns=NULL_COLUMNS), time.perf_counter() - t0


KEY_PARAMS = ("gamma", "p_gof", "sigma", "alpha", "C_avg", "r", "Q", "k_max", "cp_corr",
              "cp_core_frac", "z_cp", "a")


def report(out: Path, nulls_out: Path, verbose: bool = False) -> dict[str, pd.DataFrame]:
    """Зведення для звіту → patterns_verdicts.csv, patterns_key.csv, patterns_graphs.csv,
    nulls_z.csv поруч з out; verbose — також надрукувати."""
    tables: dict[str, pd.DataFrame] = {}
    if out.exists():
        frame = pd.read_csv(out)
        tables["patterns_verdicts"] = verdict_table(frame)
        key = frame[frame["param"].isin(KEY_PARAMS) & (frame["pattern"] != "scale_free")]
        key = key.drop_duplicates(["dataset", "param"])
        tables["patterns_key"] = key.pivot_table(index="dataset", columns="param",
                                                 values="value")
        tables["patterns_graphs"] = frame.groupby("dataset")[["domain", "n", "m"]].first()
    if nulls_out.exists():
        z = pd.read_csv(nulls_out)
        tables["nulls_z"] = z.pivot_table(index="dataset", columns=["model", "stat"],
                                          values="z")
    for name, df in tables.items():
        df.to_csv(out.with_name(f"{name}.csv"))
        if verbose:
            print(f"\n{name}\n{df.round(3).to_string()}")
    return tables


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--datasets", nargs="+", help="за замовчуванням — увесь корпус без large")
    ap.add_argument("--large", action="store_true", help="включити великі графи корпусу")
    ap.add_argument("--null-models", nargs="+", default=["edge_swap", "configuration"],
                    choices=sorted(NULL_MODELS))
    ap.add_argument("--n-null", type=int, default=100, help="реалізацій кожної нуль-моделі")
    ap.add_argument("--n-boot", type=int, default=100, help="бутстреп критерію згоди")
    ap.add_argument("--n-sources", type=int, default=200, help="джерел BFS для L і d_eff")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--nulls-out", type=Path, default=DEFAULT_NULLS)
    ap.add_argument("--resume", action="store_true", help="пропустити графи, наявні в обох CSV")
    ap.add_argument("--report", action="store_true", help="лише вивести таблиці")
    return ap.parse_args(argv)


def _done(out: Path, nulls_out: Path) -> set[str]:
    if not (out.exists() and nulls_out.exists()):
        return set()
    return set(pd.read_csv(out)["dataset"]) & set(pd.read_csv(nulls_out)["dataset"])


def _append(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path]:
    args = parse_args(argv)
    if args.report:
        report(args.out, args.nulls_out, verbose=True)
        return args.out, args.nulls_out
    entries = load_corpus(args.corpus, args.datasets, args.large)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.resume:
        done = _done(args.out, args.nulls_out)
        for path in (args.out, args.nulls_out):     # прибрати неповні графи
            if path.exists():
                df = pd.read_csv(path)
                df[df["dataset"].isin(done)].to_csv(path, index=False)
        entries = [e for e in entries if e.name not in done]
        print(f"--resume: готові {sorted(done)}; лишилось {len(entries)}")
    else:
        for path in (args.out, args.nulls_out):
            path.unlink(missing_ok=True)
    task = (args.seed, args.null_models, args.n_null, args.n_boot, args.n_sources)

    def save(name: str, result: tuple[pd.DataFrame, pd.DataFrame, float]) -> None:
        frame, nulls, elapsed = result
        _append(frame, args.out)
        _append(nulls, args.nulls_out)
        print(f"[{name}] готово за {elapsed:.0f} с", flush=True)

    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            futs = {ex.submit(run_one, e, *task): e.name for e in entries}
            for f in as_completed(futs):
                save(futs[f], f.result())
    else:
        for e in entries:
            save(e.name, run_one(e, *task))
    report(args.out, args.nulls_out)
    return args.out, args.nulls_out


if __name__ == "__main__":
    main()
