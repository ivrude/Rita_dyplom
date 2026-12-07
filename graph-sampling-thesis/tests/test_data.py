import networkx as nx
import pytest

from pps.data import load_edgelist, load_node_dates


def test_load_edgelist(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("# comment\n1 2\n2 3\n3 3\n10 11\n")
    g = load_edgelist(f)
    assert isinstance(g, nx.Graph)
    assert g.number_of_nodes() == 3          # лишилась найбільша компонента
    assert nx.number_of_selfloops(g) == 0


def test_load_edgelist_keeps_ids(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("100 200\n200 300\n")
    assert set(load_edgelist(f, relabel=False).nodes()) == {100, 200, 300}


def test_load_node_dates(tmp_path):
    f = tmp_path / "dates.txt"
    f.write_text("# cross-listed papers have ids 11<true_id>\n"
                 "9203201\t1992-02-24\n119203201\t1992-01-01\n1001\t2000-07-02\n")
    d = load_node_dates(f)
    assert set(d) == {9203201, 1001}
    assert d[9203201] == pytest.approx(1992.0)        # найраніша з двох дат
    assert 2000.4 < d[1001] < 2000.6
