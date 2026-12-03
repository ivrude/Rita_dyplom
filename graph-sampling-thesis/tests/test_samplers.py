import networkx as nx
import pytest

from pps.samplers import SAMPLERS, get_sampler
from pps.samplers._common import edge_budget

METHODS = sorted(SAMPLERS)


@pytest.fixture(scope="module")
def graph() -> nx.Graph:
    g = nx.barabasi_albert_graph(600, 3, seed=1)
    # Нетривіальні ID: перевіряємо, що семплери не перенумеровують вузли
    return nx.relabel_nodes(g, {v: f"v{v * 7}" for v in g.nodes()})


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rho", [0.01, 0.1, 0.3, 1.0])
def test_edge_budget_and_ids(graph, method, rho):
    S = get_sampler(method)(graph, rho, 123)
    m, target = graph.number_of_edges(), edge_budget(graph.number_of_edges(), rho)
    max_deg = max(d for _, d in graph.degree())
    assert target <= S.number_of_edges() <= min(m, target + max_deg)
    assert set(S.nodes()) <= set(graph.nodes())
    assert all(graph.has_edge(u, v) for u, v in S.edges())
    assert nx.number_of_selfloops(S) == 0
    assert not S.is_directed()


@pytest.mark.parametrize("method", METHODS)
def test_reproducible(graph, method):
    f = get_sampler(method)
    a, b, c = f(graph, 0.1, 5), f(graph, 0.1, 5), f(graph, 0.1, 6)
    assert set(a.nodes()) == set(b.nodes()) and set(a.edges()) == set(b.edges())
    assert set(a.edges()) != set(c.edges())


@pytest.mark.parametrize("method", ["random_node", "random_walk", "mhrw", "forest_fire"])
def test_node_based_are_induced(graph, method):
    S = get_sampler(method)(graph, 0.2, 9)
    assert S.number_of_edges() == graph.subgraph(S.nodes()).number_of_edges()


def test_random_edge_exact(graph):
    S = get_sampler("random_edge")(graph, 0.2, 0)
    assert S.number_of_edges() == round(0.2 * graph.number_of_edges())


@pytest.mark.parametrize("method", METHODS)
def test_disconnected_graph(method):
    g = nx.disjoint_union_all([nx.cycle_graph(30), nx.complete_graph(8), nx.empty_graph(5)])
    S = get_sampler(method)(g, 1.0, 0)
    assert S.number_of_edges() == g.number_of_edges()


@pytest.mark.parametrize("method", METHODS)
def test_invalid_rho_and_empty(method):
    f = get_sampler(method)
    with pytest.raises(ValueError):
        f(nx.path_graph(5), 0.0, 0)
    with pytest.raises(ValueError):
        f(nx.path_graph(5), 1.5, 0)
    assert f(nx.empty_graph(4), 0.5, 0).number_of_edges() == 0


def test_unknown_sampler():
    with pytest.raises(ValueError):
        get_sampler("nope")
