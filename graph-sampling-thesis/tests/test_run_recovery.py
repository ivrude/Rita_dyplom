import networkx as nx
import numpy as np
import pandas as pd
import pytest
import yaml

from pps.estimation import PATTERN_TARGETS
from pps.experiments import run_baselines as rb
from pps.experiments import run_recovery as rr


def test_subgraph_params():
    g = nx.karate_club_graph()
    p = rr.subgraph_params(g)
    assert set(p) == set(PATTERN_TARGETS)
    assert p["r"] == pytest.approx(nx.degree_assortativity_coefficient(g))
    assert p["C_avg"] == pytest.approx(nx.average_clustering(g))


def test_run_recovery_small(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    nx.write_edgelist(nx.powerlaw_cluster_graph(400, 3, 0.5, seed=0), raw / "toy.txt",
                      data=False)
    monkeypatch.setattr(rb, "RAW", raw)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"seed": 42, "datasets": ["toy"]}), encoding="utf-8")
    out = tmp_path / "rec.csv"
    args = ["--config", str(cfg), "--out", str(out), "--methods", "random_walk", "pps",
            "--rhos", "0.2", "--runs", "2"]
    summ = rr.main(args)
    df = pd.read_csv(out)
    assert list(df.columns) == rr.COLUMNS
    assert len(df) == 2 * 1 * 2 * len(rr.ESTIMATORS) * len(PATTERN_TARGETS)
    assert df.groupby("param")["truth"].nunique().eq(1).all()
    assert set(summ["estimator"]) == set(rr.ESTIMATORS)
    assert (tmp_path / "recovery_summary.csv").exists()
    rw = summ[(summ.method == "random_walk") & (summ.param == "gamma")]
    bias = rw.set_index("estimator")["bias"]
    assert np.isfinite(bias).all()
    rr.main(args + ["--resume"])
    assert len(pd.read_csv(out)) == len(df)
