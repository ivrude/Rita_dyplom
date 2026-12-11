import networkx as nx
import pandas as pd

from pps.experiments import run_large as rl
from pps.patterns.synthetic import cm_pl_graph


def test_cm_pl_graph_fixed_params():
    g, params = cm_pl_graph(3000, 2.5, 8.0, seed=1)
    assert nx.is_connected(g) and g.number_of_nodes() > 2500
    assert params["gamma"] == 2.5 and params["k_min"] == 3
    g2, _ = cm_pl_graph(3000, 2.5, 8.0, seed=1)
    assert set(g.edges()) == set(g2.edges())


def test_run_large_small(tmp_path):
    out = tmp_path / "large.csv"
    args = ["--graphs", "cm_pl-1500", "--methods", "pps", "pps_nocorr", "random_node",
            "--runs", "2", "--out", str(out)]
    tables = rl.main(args)
    df = pd.read_csv(out)
    assert len(df) == 3 * 2 and {"D", "dev_gamma", "poststrat_r", "time_s"} <= set(df)
    cost = pd.read_csv(tmp_path / "large_cost.csv")
    assert {"load", "profile_G", "theta_G", "truth_E13", "pps_profile"} <= set(cost["stage"])
    summ = tables["large_summary"]
    assert set(summ["method"]) == {"pps", "pps_nocorr", "random_node"}
    assert 0 <= summ["theta_reproduced"].min() <= summ["theta_reproduced"].max() <= 1
    assert set(tables["large_correction"]["method"]) == {"pps"}
    rl.main(args + ["--resume"])                     # нічого не дублює
    assert len(pd.read_csv(out)) == len(df)
    rl.main(["--out", str(out), "--report"])
