import networkx as nx
import pandas as pd
import yaml

from pps.estimation import local_triangles
from pps.experiments import run_baselines as rb
from pps.experiments import run_compression as rc


def test_aux_bytes_counts_true_triangles():
    g = nx.complete_graph(6)
    S = g.subgraph([0, 1])
    # d_i = 5, t_i = C(5, 2) = 10 → по 1 байту varint на число
    assert rc.aux_bytes(g, S) == 4
    a = nx.to_scipy_sparse_array(g, format="csr")
    assert local_triangles(a)[0] == 10


def test_run_compression_small(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    nx.write_edgelist(nx.powerlaw_cluster_graph(400, 3, 0.4, seed=0), raw / "toy.txt",
                      data=False)
    monkeypatch.setattr(rb, "RAW", raw)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"seed": 42, "datasets": ["toy"]}), encoding="utf-8")
    out = tmp_path / "c.csv"
    rc.main(["--config", str(cfg), "--out", str(out), "--methods", "random_node", "pps",
             "--rhos", "0.2", "--runs", "1", "--queries", "50"])
    df = pd.read_csv(out)
    g = df[df.method == "G"].set_index("format")
    assert {"edgelist_txt", "edgelist_gzip", "csr_int32", "delta_bfs", "delta_bfs_gzip"} <= set(g.index)
    assert g.loc["delta_bfs", "bytes"] < g.loc["csr_int32", "bytes"]
    assert g.loc["delta_bfs", "access_us"] > 0
    s = df[df.method == "pps"]
    assert (s["aux_bytes"] > 0).all() and (s["total_ratio"] > 1).all()
    rc.main(["--out", str(out), "--report"])
