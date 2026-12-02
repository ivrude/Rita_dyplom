import networkx as nx

from pps.data import load_edgelist


def test_load_edgelist(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("# comment\n1 2\n2 3\n3 3\n10 11\n")
    g = load_edgelist(f)
    assert isinstance(g, nx.Graph)
    assert g.number_of_nodes() == 3          # лишилась найбільша компонента
    assert nx.number_of_selfloops(g) == 0
