"""E7: компактне зберігання подання (етап 5 PPS) → results/tables/compression.csv.

Для повного графа G і для подань S (методи × ρ × запуски) порівнюються формати:
    edgelist_txt   — текстовий список ребер (як у SNAP);
    edgelist_gzip  — він же, gzip -9 (без довільного доступу);
    csr_int32      — CSR з int32 і ID int64 (довільний доступ);
    delta_<order>  — CSR + різницеве кодування varint (pps.compression), order ∈ ORDERS;
    delta_<order>_gzip — те саме поверх gzip (архівне зберігання, без довільного доступу).
Метрики: байти, біти на ребро, час кодування, середній час отримання сусідів вузла
(delta_* — декодування з payload; csr_int32 — зріз масиву). Для S додатково — байти
допоміжних даних для оцінювачів E5/E13 (d_i і t_i з G, varint) і загальний коефіцієнт
«G у edgelist_txt / (S у delta_bfs + допоміжні)».

    python -m pps.experiments.run_compression
    python -m pps.experiments.run_compression --report
"""
from __future__ import annotations

import argparse
import gzip
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import yaml

from pps._csr import to_csr
from pps.compression import ORDERS, Decoder, baseline_sizes, encode, varint_encode
from pps.data import load_edgelist
from pps.estimation import local_triangles
from pps.experiments import run_baselines as rb
from pps.samplers import get_sampler

DEFAULT_OUT = rb.ROOT / "results" / "tables" / "compression.csv"
METHODS = ("random_node", "mhrw", "forest_fire", "pps")
RHOS = (0.10, 0.20)


def access_time(G: nx.Graph, n_queries: int, seed: int) -> dict[str, float]:
    """Середній час (мкс) отримання списку сусідів випадкового вузла."""
    rng = np.random.default_rng(seed)
    csr = to_csr(G)
    q = rng.integers(0, max(csr.n, 1), size=n_queries)
    t0 = time.perf_counter()
    for v in q:
        csr.neighbors(int(v))
    t_csr = (time.perf_counter() - t0) / n_queries * 1e6
    out = {"csr_int32": t_csr}
    for order in ORDERS:
        dec = Decoder(encode(G, order))
        dec.neighbors(0)                                    # компіляція numba
        t0 = time.perf_counter()
        for v in q:
            dec.neighbors(int(v))
        out[f"delta_{order}"] = (time.perf_counter() - t0) / n_queries * 1e6
    return out


def measure(G: nx.Graph, n_queries: int, seed: int) -> list[dict[str, Any]]:
    """Рядки «формат → байти, біти на ребро, час кодування, час доступу»."""
    m = max(G.number_of_edges(), 1)
    rows = []
    for fmt, size in baseline_sizes(G).items():
        rows.append({"format": fmt, "bytes": size, "encode_s": np.nan})
    for order in ORDERS:
        t0 = time.perf_counter()
        enc = encode(G, order)
        dt = time.perf_counter() - t0
        rows.append({"format": f"delta_{order}", "bytes": enc.nbytes(), "encode_s": dt})
        rows.append({"format": f"delta_{order}_gzip",
                     "bytes": len(gzip.compress(enc.to_bytes(), 9)), "encode_s": np.nan})
    acc = access_time(G, n_queries, seed) if n_queries else {}
    for r in rows:
        r["bits_per_edge"] = 8 * r["bytes"] / m
        r["access_us"] = acc.get(r["format"], np.nan)
    return rows


def aux_bytes(G: nx.Graph, S: nx.Graph) -> int:
    """Допоміжні дані для оцінювачів: d_i і t_i у G для вузлів S (varint)."""
    nodes = list(S.nodes())
    sub = G.subgraph(set(nodes).union(*(G.neighbors(v) for v in nodes)))
    a = nx.to_scipy_sparse_array(sub, nodelist=list(sub), format="csr", weight=None)
    pos = {v: i for i, v in enumerate(sub)}
    tri = local_triangles(a)
    idx = np.array([pos[v] for v in nodes], dtype=np.int64)
    deg = np.array([G.degree(v) for v in nodes], dtype=np.int64)
    # трикутники вузла v у G лежать у підграфі {v} ∪ N(v), тож t_i точні
    return len(varint_encode(deg)) + len(varint_encode(tri[idx].astype(np.int64)))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=rb.DEFAULT_CONFIG)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--rhos", nargs="+", type=float, default=list(RHOS))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--queries", type=int, default=2000, help="запитів сусідів для часу доступу")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--report", action="store_true")
    return ap.parse_args(argv)


def report(path: Path, verbose: bool = False) -> pd.DataFrame:
    """Зведення → compression_bits.csv, compression_access.csv, compression_samples.csv."""
    df = pd.read_csv(path)
    g = df[df["method"] == "G"]
    tables = {
        "compression_bits": g.pivot_table(index="format", columns="dataset",
                                          values="bits_per_edge"),
        "compression_access": g.pivot_table(index="format", columns="dataset",
                                            values="access_us").dropna(how="all"),
    }
    s = df[(df["method"] != "G") & (df["format"] == "delta_bfs")]
    if len(s):
        tables["compression_samples"] = s.groupby(["dataset", "method", "rho"])[
            ["n", "m", "bytes", "bits_per_edge", "aux_bytes", "total_ratio"]].mean()
    for name, t in tables.items():
        t.to_csv(path.with_name(f"{name}.csv"))
        if verbose:
            print(f"\n{name}\n{t.round(2).to_string()}")
    return df


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    args = parse_args(argv)
    if args.report:
        return report(args.out, verbose=True)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    datasets = args.datasets or cfg["datasets"]
    base_seed = int(cfg.get("seed", 0))
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        t0 = time.perf_counter()
        G = load_edgelist(rb.dataset_path(ds), relabel=False)
        g_txt = baseline_sizes(G)["edgelist_txt"]
        for r in measure(G, args.queries, base_seed):
            rows.append({"dataset": ds, "method": "G", "rho": 1.0, "run": -1,
                         "n": G.number_of_nodes(), "m": G.number_of_edges(), **r,
                         "aux_bytes": 0, "total_ratio": g_txt / r["bytes"]})
        print(f"[{ds}] G: {time.perf_counter() - t0:.1f} с", flush=True)
        for method in args.methods:
            for rho in args.rhos:
                for run in range(args.runs):
                    S = get_sampler(method)(G, rho, rb.run_seed(base_seed, run))
                    aux = aux_bytes(G, S)
                    for r in measure(S, 0, base_seed):
                        rows.append({"dataset": ds, "method": method, "rho": rho, "run": run,
                                     "n": S.number_of_nodes(), "m": S.number_of_edges(), **r,
                                     "aux_bytes": aux,
                                     "total_ratio": g_txt / (r["bytes"] + aux)})
            print(f"  [{ds}] {method}: {time.perf_counter() - t0:.0f} с", flush=True)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    return report(args.out)


if __name__ == "__main__":
    main()
