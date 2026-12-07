import networkx as nx
import pandas as pd

from pps.experiments import run_baselines as rb
from pps.experiments import run_scalability as rs


def test_complexity_exponent():
    df = pd.DataFrame({"stage": ["a"] * 3 + ["b"] * 3, "m": [10, 100, 1000] * 2,
                       "time_s": [1, 10, 100, 1, 100, 10000]})
    c = rs.complexity(df).set_index("stage")["exponent_b"]
    assert abs(c["a"] - 1) < 1e-9 and abs(c["b"] - 2) < 1e-9


def test_run_scalability_small(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name, n in (("small", 300), ("big", 900)):
        nx.write_edgelist(nx.powerlaw_cluster_graph(n, 3, 0.4, seed=0), raw / f"{name}.txt",
                          data=False)
    monkeypatch.setattr(rb, "RAW", raw)
    out, fig = tmp_path / "s.csv", tmp_path / "s.png"
    args = ["--datasets", "small", "big", "--runs", "1", "--baselines", "random_node",
            "--out", str(out), "--fig", str(fig)]
    res = rs.main(args)
    df = pd.read_csv(out)
    assert set(df["stage"]) == set(rs.STAGES) | {"baseline_random_node"}
    assert (df["time_s"] >= 0).all() and (df["peak_mb"] > 0).all()
    assert fig.exists()
    assert len(res["complexity"]) == len(rs.STAGES) + 1
    rs.main(args + ["--resume"])
    assert len(pd.read_csv(out)) == len(df)
