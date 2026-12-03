import numpy as np
import pandas as pd
import pytest

from pps.experiments import analyze as an


def _toy() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for ds in ["a", "b"]:
        for run in range(20):
            noise = rng.normal(0, 0.01)
            for method, d in [("pps", 0.10), ("mhrw", 0.20), ("random_node", 0.30)]:
                shift = 0.15 if (ds == "b" and method == "pps") else 0.0
                rows.append({"dataset": ds, "method": method, "rho": 0.1, "run": run,
                             "d_degree": d, "D": d + shift + noise + rng.normal(0, 0.005)})
    return pd.DataFrame(rows)


def test_holm():
    adj = an.holm([0.01, 0.04, 0.03])
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert an.holm([0.9, 0.8]).max() <= 1.0


def test_summarize():
    s = an.summarize(_toy())
    row = s[(s.dataset == "a") & (s.method == "mhrw")].iloc[0]
    assert row["d_degree_mean"] == pytest.approx(0.2)
    assert row["d_degree_ci95"] == pytest.approx(0.0)
    assert row["D_ci95"] > 0


def test_compare_to_best():
    out = an.compare_to_best(_toy(), "pps", baselines=("mhrw", "random_node")).set_index("dataset")
    assert (out["best_baseline"] == "mhrw").all()
    assert out.loc["a", "verdict"] == "краще" and out.loc["a", "delta"] < 0
    assert out.loc["b", "verdict"] == "гірше"
    assert (out["n_pairs"] == 20).all()


def test_main_writes_files(tmp_path):
    src = tmp_path / "in.csv"
    _toy().to_csv(src, index=False)
    an.main(["--inputs", str(src), "--out-dir", str(tmp_path)])
    assert (tmp_path / "summary.csv").exists() and (tmp_path / "pps_vs_best.csv").exists()
