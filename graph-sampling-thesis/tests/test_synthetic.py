import networkx as nx
import pytest

from pps.patterns.synthetic import CLASSES, generate, synthetic_specs


def test_specs_reproducible_and_complete():
    a = synthetic_specs(2, (100, 200), seed=1)
    assert a == synthetic_specs(2, (100, 200), seed=1)
    assert len(a) == len(CLASSES) * 2 * 2
    assert len({s.name for s in a}) == len(a)
    with pytest.raises(ValueError):
        synthetic_specs(1, (100,), classes=("bogus",))


@pytest.mark.parametrize("cls", CLASSES)
def test_generate_each_class(cls):
    spec = next(s for s in synthetic_specs(1, (300,), seed=3) if s.cls == cls)
    g, params = generate(spec)
    assert nx.is_connected(g) and nx.number_of_selfloops(g) == 0
    assert g.number_of_nodes() >= 0.8 * 300
    assert 4 <= 2 * g.number_of_edges() / g.number_of_nodes() <= 20
    assert "k" in params
    g2, _ = generate(spec)
    assert set(g.edges()) == set(g2.edges())


def test_hk_more_clustered_than_ba():
    specs = synthetic_specs(1, (1000,), seed=0, classes=("ba", "hk"))
    ba, hk = (generate(s)[0] for s in specs)
    assert nx.transitivity(hk) > 2 * nx.transitivity(ba)
