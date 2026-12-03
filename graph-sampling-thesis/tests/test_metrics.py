import networkx as nx
import numpy as np
import pytest

from pps.metrics import PROPERTIES, compare_profiles, profile
from pps.metrics.distances import (
    ks_distance,
    nmi_distance,
    rank_distance,
    relative_difference,
)
from pps.metrics.properties import effective_diameter, local_clustering


@pytest.fixture(scope="module")
def graph() -> nx.Graph:
    return nx.relabel_nodes(nx.karate_club_graph(), lambda v: v + 100)


def test_local_clustering_matches_networkx(graph):
    expected = np.array([nx.clustering(graph, v) for v in graph.nodes()])
    assert np.allclose(local_clustering(graph), expected)


def test_effective_diameter_exact_on_path():
    # Шлях з 5 вузлів: відстані 1..4, усі джерела — точне значення
    g = nx.path_graph(5)
    d = effective_diameter(g, n_sources=10, q=0.9)
    assert 3.0 <= d <= 4.0
    assert effective_diameter(nx.empty_graph(3)) == 0.0


def test_profile_keys_and_ids(graph):
    p = profile(graph, seed=1)
    assert set(p) == set(PROPERTIES)
    assert set(p["pagerank"]) == set(graph.nodes())       # оригінальні ID
    assert set(p["communities"]) == set(graph.nodes())
    assert len(p["degree"]) == graph.number_of_nodes()
    with pytest.raises(ValueError):
        profile(graph, ["bogus"])


def test_profile_reproducible(graph):
    a, b = profile(graph, seed=7), profile(graph, seed=7)
    assert a["communities"] == b["communities"]
    assert a["eff_diameter"] == b["eff_diameter"]


def test_distances_bounds():
    assert ks_distance(np.array([1, 2, 3]), np.array([1, 2, 3])) == 0.0
    assert ks_distance(np.array([1, 1]), np.array([5, 5])) == 1.0
    assert ks_distance(np.array([]), np.array([1])) == 1.0
    assert relative_difference(4.0, 4.0) == 0.0
    assert relative_difference(2.0, 4.0) == pytest.approx(0.5)
    assert relative_difference(0.0, 0.0) == 0.0
    assert nmi_distance({1: 0, 2: 0, 3: 1}, {1: 5, 2: 5, 3: 6}) == pytest.approx(0.0)
    assert nmi_distance({1: 0}, {2: 0}) == 1.0
    pr = {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4}
    assert rank_distance(pr, pr) == pytest.approx(0.0)
    assert rank_distance(pr, {k: -v for k, v in pr.items()}) == pytest.approx(1.0)


def test_compare_identical_is_zero(graph):
    p = profile(graph, seed=0)
    d = compare_profiles(p, p)
    assert set(d) == {f"d_{k}" for k in PROPERTIES} | {"D"}
    assert all(v == pytest.approx(0.0) for v in d.values())


def test_compare_weights_and_range(graph):
    pg = profile(graph, seed=0)
    ps = profile(graph.subgraph(list(graph.nodes())[:15]).copy(), seed=0)
    d = compare_profiles(pg, ps)
    assert all(0.0 <= v <= 1.0 for v in d.values())
    assert d["D"] == pytest.approx(np.mean([d[f"d_{k}"] for k in PROPERTIES]))
    only_deg = compare_profiles(pg, ps, weights={"degree": 2.0})
    assert only_deg["D"] == pytest.approx(d["d_degree"])
    with pytest.raises(ValueError):
        compare_profiles(pg, ps, weights={"degree": -1.0})
