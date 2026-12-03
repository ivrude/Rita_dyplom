import networkx as nx
import pandas as pd
import yaml

from pps.experiments import run_baselines as rb
from pps.experiments import run_sensitivity as rs
from pps.metrics import PROPERTIES


def test_grid_dedup_and_defaults():
    cfgs = rs.unique_configs()
    # Конфігурація за замовчуванням ({}-подібні) не дублюється
    assert len(cfgs) < len(rs.GRID)
    assert sum(1 for kw in cfgs if not kw) == 1
    for param in {p for p, _, _ in rs.GRID}:
        assert any(p == param and "*" in v for p, v, _ in rs.GRID), param


def test_run_sensitivity_small(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    nx.write_edgelist(nx.powerlaw_cluster_graph(150, 3, 0.3, seed=0), raw / "toy.txt",
                      data=False)
    monkeypatch.setattr(rb, "RAW", raw)
    # Мала сітка, щоб тест був швидким
    monkeypatch.setattr(rs, "GRID", [
        ("tournament", "1", {"tournament": 1}),
        ("tournament", "3*", {}),
        ("n_iter", "0", {"n_iter": 0}),
        ("n_iter", "600*", {}),
    ])
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"seed": 42, "datasets": ["toy"],
                                   "properties": list(PROPERTIES), "weights": {}}),
                   encoding="utf-8")
    out = tmp_path / "s.csv"
    rs.main(["--config", str(cfg), "--out", str(out), "--rhos", "0.1", "--runs", "2"])

    df = pd.read_csv(out)
    assert list(df.columns) == rs.columns(PROPERTIES)
    assert len(df) == 3 * 2                    # 3 унікальні конфігурації × 2 запуски
    assert set(df.seed) == {1000, 1001}
    e = rs.expand(df)
    assert len(e) == 4 * 2 and set(e.param) == {"tournament", "n_iter"}
    t = rs.report(df)
    assert list(t.index) == [(p, v) for p, v, _ in rs.GRID]
    assert t["середнє"].between(0, 1).all()


def test_resume_appends_only_missing(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    nx.write_edgelist(nx.powerlaw_cluster_graph(150, 3, 0.3, seed=0), raw / "toy.txt",
                      data=False)
    monkeypatch.setattr(rb, "RAW", raw)
    monkeypatch.setattr(rs, "GRID", [("n_iter", "0", {"n_iter": 0}),
                                     ("n_iter", "600*", {})])
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"seed": 42, "datasets": ["toy"],
                                   "properties": list(PROPERTIES), "weights": {}}),
                   encoding="utf-8")
    out = tmp_path / "s.csv"
    args = ["--config", str(cfg), "--out", str(out), "--rhos", "0.1", "--runs", "2"]
    rs.main(args)
    full = pd.read_csv(out)
    # Імітуємо перерваний запуск: лишаємо 3 з 4 рядків
    full.iloc[:3].to_csv(out, index=False)
    assert len(rs.completed(out)) == 3
    rs.main([*args, "--resume"])
    df = pd.read_csv(out)
    assert len(df) == 4
    assert not df.duplicated(["dataset", "config", "rho", "run"]).any()
    pd.testing.assert_series_equal(df.D, full.D)   # той самий seed → той самий результат
    assert rs.completed(tmp_path / "none.csv") == set()
