import pandas as pd
import pytest

from pps.experiments import run_validation as rv
from pps.patterns.synthetic import VALIDATION_CLASSES


def test_truth_table_consistent():
    for pattern, (pos, neg) in rv.TRUTH.items():
        assert not set(pos) & set(neg), pattern
        assert set(pos) | set(neg) <= set(VALIDATION_CLASSES)
    assert rv.expectation("cm_pl", "scale_free") == "pos"
    assert rv.expectation("er", "scale_free") == "neg"
    assert rv.expectation("lfr", "scale_free") == "–"


def test_wilson():
    lo, hi = rv.wilson(5, 10)
    assert lo < 0.5 < hi and 0 <= lo and hi <= 1
    assert rv.wilson(10, 10)[1] == pytest.approx(1.0)
    assert rv.wilson(0, 10)[0] == pytest.approx(0.0)


def test_summarize_metrics():
    v = pd.DataFrame({
        "dataset": ["a", "b", "c", "d"], "cls": ["cp", "cp", "er", "er"],
        "size": [100, 200, 100, 200], "pattern": ["core_periphery"] * 4,
        "verdict": ["accepted", "rejected", "inconclusive", "accepted"],
    })
    v["expected"] = [rv.expectation(c, p) for c, p in zip(v["cls"], v["pattern"])]
    s = rv.summarize(v)
    pos = s[(s["expected"] == "pos") & (s["size"] == 0)].iloc[0]
    assert pos["metric"] == "sensitivity" and pos["value"] == 0.5
    assert pos["false_reject"] == 0.5
    neg = s[(s["expected"] == "neg") & (s["size"] == 0)].iloc[0]
    assert neg["metric"] == "specificity" and neg["value"] == 0.5


def test_run_validation_small(tmp_path):
    args = ["--per-class", "1", "--sizes", "300", "--classes", "er", "cp", "cm_pl",
            "--n-null", "3", "--n-boot", "5", "--n-sources", "30",
            "--passports-out", str(tmp_path / "vp.csv"), "--out-dir", str(tmp_path)]
    tables = rv.main(args)
    v = tables["validation"]
    assert set(v["cls"]) == {"er", "cp", "cm_pl"}
    assert set(v["pattern"]) == set(rv.PATTERNS_E14)
    assert (tmp_path / "validation_summary.csv").exists()
    n = len(pd.read_csv(tmp_path / "vp.csv"))
    rv.main(args + ["--resume"])                         # нічого не перераховує
    assert len(pd.read_csv(tmp_path / "vp.csv")) == n
    rv.main(args + ["--report"])
