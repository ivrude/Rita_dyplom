import networkx as nx
import pandas as pd
import yaml

from pps.experiments import run_baselines as rb
from pps.metrics import PROPERTIES


def test_run_baselines_small(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    g = nx.barabasi_albert_graph(200, 3, seed=0)
    nx.write_edgelist(g, raw / "toy.txt", data=False)
    monkeypatch.setattr(rb, "RAW", raw)

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({
        "seed": 42, "n_runs": 2, "sampling_fractions": [0.1, 0.3],
        "datasets": ["toy"], "methods": ["random_node", "random_edge"],
        "properties": list(PROPERTIES), "weights": {},
    }), encoding="utf-8")
    out = tmp_path / "out.csv"

    rb.main(["--config", str(cfg), "--out", str(out), "--methods", "random_node",
             "random_edge", "mhrw"])

    df = pd.read_csv(out)
    assert list(df.columns) == rb.columns(PROPERTIES)
    assert len(df) == 3 * 2 * 2
    assert set(df["seed"]) == {42, 43}
    assert df["D"].between(0, 1).all()
    assert (df["edge_ratio"] >= df["rho"] - 0.01).all()
