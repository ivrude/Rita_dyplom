import networkx as nx
import pandas as pd
import pytest
import yaml

from pps import corpus
from pps.corpus import load_corpus, load_entry
from pps.experiments import run_patterns as rp
from pps.patterns import PATTERNS


@pytest.fixture
def toy_corpus(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    nx.write_edgelist(nx.barabasi_albert_graph(150, 3, seed=0), raw / "ba.txt", data=False)
    g = nx.relabel_nodes(nx.watts_strogatz_graph(120, 6, 0.1, seed=0), lambda v: v + 500)
    nx.write_edgelist(g, raw / "ws.txt", data=False)
    (raw / "ws-dates.txt").write_text(
        "".join(f"{v}\t{2000 + v % 10}-01-01\n" for v in g.nodes()))
    nx.write_edgelist(nx.path_graph(5), raw / "big.txt", data=False)
    cfg = tmp_path / "corpus.yaml"
    cfg.write_text(yaml.safe_dump({"graphs": [
        {"name": "ba", "domain": "synthetic", "file": "ba.txt"},
        {"name": "ws", "domain": "synthetic", "file": "ws.txt", "dates": "ws-dates.txt"},
        {"name": "big", "domain": "synthetic", "file": "big.txt", "large": True},
    ]}), encoding="utf-8")
    monkeypatch.setattr(corpus, "RAW", raw)
    return cfg


def test_load_corpus_and_entry(toy_corpus):
    names = [e.name for e in load_corpus(toy_corpus)]
    assert names == ["ba", "ws"]
    assert len(load_corpus(toy_corpus, large=True)) == 3
    assert [e.name for e in load_corpus(toy_corpus, ["big"])] == ["big"]
    with pytest.raises(ValueError):
        load_corpus(toy_corpus, ["nope"])
    G, t = load_entry(load_corpus(toy_corpus, ["ws"])[0])
    assert t is not None and set(t) == set(G.nodes()) and min(G.nodes()) >= 500
    G, t = load_entry(load_corpus(toy_corpus, ["ba"])[0])
    assert t is None


def test_run_patterns_small(toy_corpus, tmp_path):
    out, nulls = tmp_path / "p.csv", tmp_path / "n.csv"
    args = ["--corpus", str(toy_corpus), "--out", str(out), "--nulls-out", str(nulls),
            "--n-null", "3", "--n-boot", "5", "--n-sources", "50"]
    rp.main(args)
    p, z = pd.read_csv(out), pd.read_csv(nulls)
    assert set(p["dataset"]) == {"ba", "ws"}
    assert set(p["pattern"]) == set(PATTERNS)
    assert list(z.columns) == rp.NULL_COLUMNS
    assert set(z["model"]) == {"edge_swap", "configuration"}
    temporal = p[(p.pattern == "densification") & (p.param == "temporal")]
    assert dict(zip(temporal.dataset, temporal.value)) == {"ba": 0.0, "ws": 1.0}
    assert "cp_corr" in set(z["stat"])
    vt = rp.verdict_table(p)
    assert vt.loc["ba", "densification"] == "–"           # без часових даних — не застосовна
    assert vt.loc["ws", "densification"] != "–"

    rp.main(args + ["--resume"])                  # нічого не перераховує й не дублює
    assert len(pd.read_csv(out)) == len(p)
    rp.main(args + ["--report"])
