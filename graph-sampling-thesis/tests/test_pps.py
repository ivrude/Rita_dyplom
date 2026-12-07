import math

import networkx as nx
import numpy as np
import pytest

from pps.metrics.distances import ks_distance
from pps.samplers import get_sampler
from pps.samplers._common import IndexedSet, edge_budget
from pps.samplers.pps import build_profile, correct, get_profile, pps, stratified_sample
from pps.samplers.pps.correction import (
    PATTERN_PROPERTIES,
    IncrementalState,
    Objective,
    assortativity_sub,
    hierarchy_alpha,
    ks_presorted,
)
from pps.samplers.pps.profiling import degree_bins

VARIANTS = [
    "pps", "pps_nocorr", "pps_prop", "pps_prop_nocorr", "pps_degstrata", "pps_t1",
    "pps_patterns",
]


@pytest.fixture(scope="module")
def graph() -> nx.Graph:
    g = nx.powerlaw_cluster_graph(800, 3, 0.3, seed=2)
    return nx.relabel_nodes(g, {v: f"n{v}" for v in g.nodes()})


def test_indexed_set():
    s = IndexedSet()
    for x in [5, 7, 9, 7]:
        s.add(x)
    assert len(s) == 3 and 7 in s
    s.discard(5)
    s.discard(42)
    assert sorted(s.items) == [7, 9] and 5 not in s
    assert s.choice(0.0) in (7, 9) and s.choice(0.999) in (7, 9)


def test_degree_bins():
    deg = np.array([0, 1, 2, 3, 4, 7, 8, 1000])
    assert degree_bins(deg, 4).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError):
        degree_bins(deg, 0)


def test_profile_strata(graph):
    gp = build_profile(graph, n_deg_bins=4, min_comm_size=30, seed=0)
    assert gp.csr.n == graph.number_of_nodes() and gp.m == graph.number_of_edges()
    assert gp.strata.min() == 0 and gp.strata.max() == gp.n_strata - 1
    assert gp.stratum_sizes.sum() == graph.number_of_nodes()
    # Вузли з однаковими (спільнота, інтервал) — в одній страті, і навпаки
    keys = gp.community * 4 + gp.degree_bin
    for h in range(gp.n_strata):
        assert len(set(keys[gp.strata == h])) == 1
    # Дрібні спільноти злито: усі «великі» мітки мають ≥ 30 вузлів, крім, можливо, останньої
    counts = np.bincount(gp.community)
    assert (counts[:-1] >= 30).all()
    core = nx.core_number(nx.convert_node_labels_to_integers(graph))
    assert gp.kcore.tolist() == [core[i] for i in range(graph.number_of_nodes())]


def test_profile_cache(graph):
    a = get_profile(graph, 6, 20, 0)
    assert get_profile(graph, 6, 20, 0) is a
    assert get_profile(graph, 5, 20, 0) is not a
    g2 = graph.copy()
    b = get_profile(g2, 6, 20, 0)
    g2.add_edge("x", "y")
    assert get_profile(g2, 6, 20, 0) is not b       # граф змінився — профіль новий


@pytest.mark.parametrize("mode", ["proportional", "connected"])
@pytest.mark.parametrize("rho", [0.05, 0.3])
def test_stratified_proportions(graph, mode, rho):
    gp = get_profile(graph)
    target = edge_budget(gp.m, rho)
    grower = stratified_sample(gp, target, np.random.default_rng(1), mode=mode)
    assert grower.edges >= target
    t = len(grower.order)
    taken = np.bincount(gp.strata[grower.order], minlength=gp.n_strata)
    expected = t * gp.stratum_sizes / gp.csr.n
    assert np.abs(taken - expected).max() <= 1.0 + 1e-9


def test_connected_mode_is_more_connected(graph):
    gp = get_profile(graph)
    target = edge_budget(gp.m, 0.1)

    def n_components(mode: str) -> float:
        out = []
        for s in range(5):
            gr = stratified_sample(gp, target, np.random.default_rng(s), mode=mode)
            out.append(nx.number_connected_components(gr.subgraph(graph)))
        return float(np.mean(out))

    assert n_components("connected") < n_components("proportional")


def test_ks_presorted_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.integers(0, 15, 200), rng.integers(0, 12, 37)
        assert ks_presorted(np.sort(a), b) == pytest.approx(ks_distance(a, b))
    assert ks_presorted(np.array([]), np.array([1])) == 1.0


def test_incremental_state_matches_full_recompute(graph):
    gp = get_profile(graph)
    rng = np.random.default_rng(4)
    st = IncrementalState(gp, rng.choice(gp.csr.n, 200, replace=False))
    for _ in range(300):                       # випадкові додавання й вилучення
        if rng.random() < 0.5 and len(st.members) > 2:
            st.remove(st.members.choice(rng.random()))
        else:
            v = int(rng.integers(gp.csr.n))
            if not st.in_s[v]:
                st.add(v)
    idx = st.indices()
    sub = gp.adj[idx][:, idx]
    assert st.m == sub.nnz // 2
    assert (st.cnt[idx] == np.asarray(sub.sum(axis=1)).ravel()).all()
    tri = np.asarray((sub @ sub).multiply(sub).sum(axis=1)).ravel() / 2
    assert (st.tri[idx] == tri).all()


def test_correction_improves(graph):
    gp = get_profile(graph)
    target = edge_budget(gp.m, 0.1)
    rng = np.random.default_rng(3)
    grower = stratified_sample(gp, target, rng, mode="connected")
    idx0 = np.asarray(grower.order)
    idx1, info = correct(gp, idx0, target, rng, n_iter=100)
    assert info.j_final <= info.j_initial
    assert info.iterations >= 1 and info.n_initial == len(idx0) and info.n_final == len(idx1)
    j, m = Objective(gp)(idx1)                 # інкрементний J збігається з повним
    assert j == pytest.approx(info.j_final)
    assert target <= m <= max(grower.edges, math.ceil(target * 1.05))


def test_correction_noop_cases(graph):
    gp = get_profile(graph)
    idx = np.arange(50)
    out, info = correct(gp, idx, 1, np.random.default_rng(0), n_iter=0)
    assert (out == idx).all() and info.iterations == 0


def test_objective_validation(graph):
    gp = get_profile(graph)
    with pytest.raises(ValueError):
        Objective(gp, ("pagerank",))
    with pytest.raises(ValueError):
        Objective(gp, ("degree",), weights={"degree": -1.0})
    obj = Objective(gp, ("degree", "kcore"), weights={"kcore": 1.0})
    assert obj.lam == {"degree": 0.0, "kcore": 1.0}
    j, m = obj(np.arange(gp.csr.n))
    assert j == pytest.approx(0.0) and m == gp.m


@pytest.mark.parametrize("name", VARIANTS)
def test_variants_budget_ids_reproducible(graph, name):
    f = get_sampler(name)
    S = f(graph, 0.2, 11)
    target = edge_budget(graph.number_of_edges(), 0.2)
    max_deg = max(d for _, d in graph.degree())
    assert target <= S.number_of_edges() <= max(target + max_deg, math.ceil(target * 1.05))
    assert set(S.nodes()) <= set(graph.nodes())
    assert S.number_of_edges() == graph.subgraph(S.nodes()).number_of_edges()
    T = f(graph, 0.2, 11)
    assert set(S.edges()) == set(T.edges())
    assert ("j_final" in S.graph["pps"]) == (not name.endswith("nocorr"))


def test_pps_invalid_mode(graph):
    with pytest.raises(ValueError):
        pps(graph, 0.1, 0, mode="bogus")


def test_tournament_denser_and_validated(graph):
    gp = get_profile(graph)
    target = edge_budget(gp.m, 0.1)

    def mean_nodes(k: int) -> float:
        return float(np.mean([
            len(stratified_sample(gp, target, np.random.default_rng(s), tournament=k).order)
            for s in range(5)
        ]))

    assert mean_nodes(5) < mean_nodes(1)
    with pytest.raises(ValueError):
        stratified_sample(gp, target, np.random.default_rng(0), tournament=0)


def test_pattern_terms_match_reference(graph):
    from pps.patterns.clustering_degree import hierarchy_exponent

    gp = get_profile(graph)
    assert assortativity_sub(gp.adj) == pytest.approx(
        nx.degree_assortativity_coefficient(graph))
    assert hierarchy_alpha(gp.degree, gp.clustering) == pytest.approx(
        hierarchy_exponent(graph)["alpha"])
    obj = Objective(gp, ("assort",))
    idx = np.arange(300)
    sub = graph.subgraph([gp.csr.nodes[i] for i in idx])
    j, _ = obj(idx)
    expected = abs(nx.degree_assortativity_coefficient(sub) - obj.r_g) / 2
    assert j == pytest.approx(expected)
    j_full, _ = Objective(gp, PATTERN_PROPERTIES)(np.arange(gp.csr.n))
    assert j_full == pytest.approx(0.0)


def test_pps_patterns_correction_improves(graph):
    gp = get_profile(graph)
    target = edge_budget(gp.m, 0.1)
    rng = np.random.default_rng(5)
    idx0 = np.asarray(stratified_sample(gp, target, rng, mode="connected").order)
    idx1, info = correct(gp, idx0, target, rng, properties=PATTERN_PROPERTIES, n_iter=100)
    assert info.j_final <= info.j_initial
    j, _ = Objective(gp, PATTERN_PROPERTIES)(idx1)
    assert j == pytest.approx(info.j_final)
