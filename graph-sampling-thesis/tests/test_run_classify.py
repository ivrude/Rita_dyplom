import networkx as nx
import numpy as np
import pandas as pd

from pps.experiments import run_classify as rc
from pps.patterns import passport, passport_frame


def _real_frame() -> pd.DataFrame:
    frames = []
    for name, g in (("karate", nx.karate_club_graph()),
                    ("ws", nx.connected_watts_strogatz_graph(300, 8, 0.1, seed=0)),
                    ("ba", nx.barabasi_albert_graph(300, 4, seed=0))):
        res = passport(g, n_null=3, n_boot=5, n_sources=50)
        frames.append(passport_frame(res, dataset=name, domain="test",
                                     n=g.number_of_nodes(), m=g.number_of_edges()))
    return pd.concat(frames)


def test_feature_table():
    X = rc.feature_table(_real_frame())
    assert list(X.columns) == list(rc.FEATURES)
    assert list(X.index) == sorted(["karate", "ws", "ba"])
    assert X.loc["ws", "C_avg"] > X.loc["ba", "C_avg"]
    assert np.isfinite(X.loc["ba", "gamma"])


def test_run_classify_small(tmp_path):
    real = tmp_path / "patterns.csv"
    _real_frame().to_csv(real, index=False)
    synth = tmp_path / "synth.csv"
    args = ["--per-class", "4", "--sizes", "200", "300", "--n-null", "2", "--n-boot", "3",
            "--n-sources", "30", "--cv-repeats", "2", "--trees", "30", "--synthetic-out", str(synth), "--real", str(real),
            "--out-dir", str(tmp_path), "--fig-dir", str(tmp_path / "fig")]
    tables = rc.main(args)
    s = tables["summary"]
    full = s[(s.features == "full") & (s.setting == "cv5x2")]["accuracy"].iloc[0]
    major = s[s.features == "majority"]["accuracy"].iloc[0]
    assert full > major + 0.3
    assert tables["confusion"].to_numpy().sum() == 2 * len(pd.read_csv(synth)["dataset"].unique())
    assert set(tables["real"].index) == {"karate", "ws", "ba"}
    assert (tmp_path / "fig" / "e11_pca.png").exists()
    assert (tmp_path / "fig" / "e11_real_dendrogram.png").exists()
    rc.main(args + ["--resume"])                         # кеш: нічого не перераховує
    assert len(pd.read_csv(synth)["dataset"].unique()) == 5 * 4 * 2
    rc.main(args + ["--report"])
