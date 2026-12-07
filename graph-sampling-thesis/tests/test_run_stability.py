import networkx as nx
import numpy as np
import pandas as pd
import pytest
import yaml

from pps.experiments import run_baselines as rb
from pps.experiments import run_stability as rs
from pps.patterns.params import PARAMS, deviation, pattern_params


def test_pattern_params_and_deviation():
    g = nx.karate_club_graph()
    th = pattern_params(g, seed=0, n_sources=50)
    assert set(th) == set(PARAMS)
    assert th["r"] == pytest.approx(nx.degree_assortativity_coefficient(g))
    assert th["C"] == pytest.approx(nx.transitivity(g))
    assert th["k_mean"] == pytest.approx(2 * 78 / 34)
    assert th["k_max"] == 4 and th["k_max_norm"] == pytest.approx(4 / th["k_mean"])
    assert all(np.isnan(v) for v in pattern_params(nx.empty_graph(3)).values())
    assert deviation(2.0, 4.0, "gamma") == pytest.approx(-0.5)
    assert deviation(0.1, 0.3, "r") == pytest.approx(-0.2)
    assert np.isnan(deviation(np.nan, 1.0, "gamma"))
    assert np.isnan(deviation(1.0, 0.0, "C"))


def test_classify_curve():
    rhos = np.array([0.05, 0.1, 0.2, 0.3])
    zero = np.zeros(4)
    assert rs.classify_curve(rhos, np.array([0.3, 0.05, 0.02, 0.01]), zero, "C") == "stable"
    lin = -0.4 - 0.2 * np.log(rhos)            # велике, але лінійне від log ρ
    assert rs.classify_curve(rhos, lin, 0.01 * np.ones(4), "C") == "predictable"
    noisy = np.array([0.5, -0.4, 0.6, -0.5])
    assert rs.classify_curve(rhos, noisy, 0.01 * np.ones(4), "C") == "unstable"
    assert rs.classify_curve(rhos, lin, 10 * np.ones(4), "C") == "unstable"


def test_run_stability_small(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    nx.write_edgelist(nx.powerlaw_cluster_graph(300, 3, 0.5, seed=0), raw / "toy.txt",
                      data=False)
    monkeypatch.setattr(rb, "RAW", raw)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"seed": 42, "datasets": ["toy"]}), encoding="utf-8")
    out = tmp_path / "stab.csv"
    args = ["--config", str(cfg), "--out", str(out), "--fig-dir", str(tmp_path / "fig"),
            "--methods", "random_node", "pps", "pps_patterns", "--rhos", "0.1", "0.3",
            "--runs", "2"]
    res = rs.main(args)
    df = pd.read_csv(out)
    assert list(df.columns) == rs.COLUMNS
    assert len(df) == 3 * 2 * 2 * len(PARAMS)
    assert set(res["classes"]["class"]) <= {"stable", "predictable", "unstable"}
    assert (tmp_path / "fig" / "e12_toy.png").exists()
    assert (tmp_path / "stability_classes.csv").exists()
    h3 = res["h3"]
    assert set(h3["param"]) <= set(PARAMS) and len(h3) > 0
    assert h3["p_wilcoxon"].between(0, 1).all()
    rs.main(args + ["--resume"])
    assert len(pd.read_csv(out)) == len(df)
