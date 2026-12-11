import networkx as nx
import numpy as np
import pytest

from pps.patterns import (
    PATTERNS,
    VERDICTS,
    passport,
    passport_frame,
    passport_vector,
    verdict_table,
)
from pps.patterns.assort import (
    assortativity,
    assortativity_verdict,
    degree_correlations,
    knn_spectrum,
)
from pps.patterns.clustering_degree import (
    clustering_spectrum,
    hierarchy_exponent,
    hierarchy_verdict,
)
from pps.patterns.mesoscale import (
    bfs_growth_series,
    community_structure,
    community_verdict,
    core_structure,
    core_verdict,
    densification,
    densification_verdict,
    temporal_growth_series,
)
from pps.patterns.nulls import (
    configuration,
    edge_arrays,
    edge_swap,
    erdos_renyi,
    null_zscores,
    zscores,
)
from pps.patterns.powerlaw_fit import (
    Comparison,
    compare_alternatives,
    fit_power_law,
    gof_pvalue,
    heavy_tail_verdicts,
    sample_power_law,
)
from pps.patterns.smallworld import small_world, small_world_verdict
from pps.patterns.stats import (
    basic_stats,
    core_periphery_fit,
    cp_stats,
    mean_path_length,
    to_igraph,
)


@pytest.fixture(scope="module")
def ba() -> nx.Graph:
    g = nx.barabasi_albert_graph(800, 3, seed=1)
    return nx.relabel_nodes(g, lambda v: v + 1000)          # нетривіальні ID


@pytest.fixture(scope="module")
def karate() -> nx.Graph:
    return nx.karate_club_graph()


# --- степеневий закон ---

def test_power_law_recovers_gamma():
    rng = np.random.default_rng(0)
    x = sample_power_law(rng, 2.5, 3, 5000)
    fit = fit_power_law(x)
    assert fit.gamma == pytest.approx(2.5, abs=0.12)
    assert fit.k_min <= 6
    lo, hi = fit.gamma_ci
    assert lo < fit.gamma < hi


def test_power_law_fixed_kmin_and_empty():
    x = sample_power_law(np.random.default_rng(1), 3.0, 2, 2000)
    assert fit_power_law(x, k_min=2).k_min == 2
    assert np.isnan(fit_power_law(np.array([], dtype=int)).gamma)


def test_gof_and_alternatives_power_law_vs_geometric():
    rng = np.random.default_rng(2)
    pl = sample_power_law(rng, 2.3, 2, 3000)
    fit = fit_power_law(pl, max_candidates=30)
    p = gof_pvalue(pl, fit, n_boot=20, seed=3, max_candidates=15)
    assert 0.0 <= p <= 1.0
    comps = compare_alternatives(pl, fit)
    assert comps["exponential"].R > 0 and comps["exponential"].p < 0.1
    heavy, _ = heavy_tail_verdicts(p, comps)
    assert heavy == "accepted"

    # Для тонкого хвоста KS-вибір k_min залишає крихітний хвіст, тому k_min фіксуємо
    geo = rng.geometric(0.2, size=3000)
    fit_g = fit_power_law(geo, k_min=1)
    comps_g = compare_alternatives(geo, fit_g)
    assert comps_g["exponential"].R < 0
    assert heavy_tail_verdicts(0.0, comps_g) == ("rejected", "rejected")


def test_gof_reproducible():
    x = sample_power_law(np.random.default_rng(4), 2.7, 2, 1000)
    fit = fit_power_law(x, max_candidates=20)
    a = gof_pvalue(x, fit, n_boot=5, seed=9, max_candidates=10)
    assert a == gof_pvalue(x, fit, n_boot=5, seed=9, max_candidates=10)


# --- нульові моделі ---

def test_edge_arrays(karate):
    nodes, u, v = edge_arrays(karate)
    assert len(u) == karate.number_of_edges()
    assert np.all(u < v)
    assert {(nodes[a], nodes[b]) for a, b in zip(u, v)} <= {
        (min(e), max(e)) for e in karate.edges()
    }


def test_edge_swap_preserves_degrees_and_ids(ba):
    r = edge_swap(ba, seed=5)
    assert set(r.nodes()) == set(ba.nodes())
    assert dict(r.degree()) == dict(ba.degree())
    assert nx.number_of_selfloops(r) == 0
    assert set(map(frozenset, r.edges())) != set(map(frozenset, ba.edges()))
    r2 = edge_swap(ba, seed=5)
    assert set(map(frozenset, r.edges())) == set(map(frozenset, r2.edges()))


def test_configuration_and_er(ba):
    c = configuration(ba, seed=1)
    assert set(c.nodes()) == set(ba.nodes())
    assert nx.number_of_selfloops(c) == 0
    assert c.number_of_edges() >= 0.95 * ba.number_of_edges()
    e = erdos_renyi(ba, seed=1)
    assert e.number_of_nodes() == ba.number_of_nodes()
    assert e.number_of_edges() == ba.number_of_edges()
    assert nx.number_of_selfloops(e) == 0


def test_zscores_and_null_zscores(karate):
    z = zscores({"a": 3.0, "b": 1.0}, {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([1.0, 1.0])})
    assert z["a"]["z"] == pytest.approx(1.0)
    assert z["b"]["z"] == 0.0
    ws = nx.connected_watts_strogatz_graph(200, 6, 0.1, seed=0)
    res = null_zscores(ws, basic_stats, "edge_swap", n_samples=5, seed=0)
    assert set(res) == {"C", "C_avg", "r", "Q", "k_max", "cp_corr"}
    assert res["C"]["z"] > 2                    # кластеризація WS значно вища за нуль
    with pytest.raises(ValueError):
        null_zscores(karate, basic_stats, "bogus", n_samples=1)


# --- окремі закономірності ---

def test_basic_stats_match_networkx(karate):
    s = basic_stats(karate, seed=0)
    assert s["C"] == pytest.approx(nx.transitivity(karate))
    assert s["C_avg"] == pytest.approx(nx.average_clustering(karate))
    assert s["r"] == pytest.approx(nx.degree_assortativity_coefficient(karate))
    assert s["k_max"] == max(nx.core_number(karate).values())
    assert 0.3 < s["Q"] < 0.5


def test_mean_path_length_exact_when_all_sources(karate):
    assert mean_path_length(karate, n_sources=100) == pytest.approx(
        nx.average_shortest_path_length(karate))


def test_small_world_on_watts_strogatz():
    ws = nx.connected_watts_strogatz_graph(500, 10, 0.05, seed=1)
    sw = small_world(ws, n_null=3, n_sources=100, seed=0)
    assert sw["sigma"] > 3
    assert small_world_verdict(sw) == "accepted"
    lattice = nx.grid_2d_graph(20, 20)
    sw_l = small_world(lattice, n_null=3, n_sources=100, seed=0)
    assert small_world_verdict(sw_l) != "accepted"


def test_clustering_spectrum_and_hierarchy(karate, ba):
    ks, ck, counts = clustering_spectrum(karate)
    deg = dict(karate.degree())
    for k, c in zip(ks, ck):
        nodes = [v for v in karate if deg[v] == k]
        assert c == pytest.approx(np.mean([nx.clustering(karate, v) for v in nodes]))
    assert counts.sum() == sum(1 for v in deg.values() if v >= 2)
    h = hierarchy_exponent(ba)
    lo, hi = h["alpha_ci"]
    assert lo <= h["alpha"] <= hi


def test_assortativity_matches_networkx(karate, ba):
    a = assortativity(karate)
    assert a["r"] == pytest.approx(nx.degree_assortativity_coefficient(karate))
    assert a["r_se"] > 0
    lo, hi = a["r_ci"]
    assert lo < a["r"] < hi < 0                # karate дисасортативний
    ks, knn, _ = knn_spectrum(karate)
    expected = nx.average_degree_connectivity(karate)
    for k, val in zip(ks, knn):
        assert val == pytest.approx(expected[int(k)])
    assert degree_correlations(ba)["mu"] == pytest.approx(degree_correlations(ba)["mu"])


def test_community_and_core(karate):
    c = community_structure(karate, seed=0)
    assert c["Q"] == pytest.approx(basic_stats(karate, 0)["Q"])
    assert c["n_communities"] >= 2
    k = core_structure(karate)
    assert k["k_max"] == 4
    assert 0 < k["top_core_share"] <= 1


def test_bfs_growth_series_nested():
    g = nx.complete_graph(30)
    n, m = bfs_growth_series(g, n_points=5, seed=0, start_frac=0.1)
    assert n[-1] == 30 and m[-1] == g.number_of_edges()
    assert np.allclose(m, n * (n - 1) / 2)     # префікс повного графа — повний граф
    d = densification(g, n_starts=2, n_points=6, seed=0)
    assert d["a"] > 1.5


# --- паспорт ---

def test_passport_full(ba):
    res = passport(ba, seed=0, n_null=4, n_boot=10, n_sources=100)
    assert [r.pattern for r in res] == list(PATTERNS)
    assert all(r.verdict in VERDICTS for r in res)
    by = {r.pattern: r for r in res}
    assert by["heavy_tail"].verdict == "accepted"
    assert by["small_world"].params["sigma"] > 1
    frame = passport_frame(res, dataset="ba")
    assert {"dataset", "pattern", "verdict", "param", "value", "ci_low", "ci_high"} <= set(frame)
    vt = verdict_table(frame)
    assert list(vt.index) == ["ba"] and list(vt.columns) == list(PATTERNS)
    vec = passport_vector(res)
    assert "heavy_tail.gamma" in vec and not any(k.startswith("scale_free") for k in vec)


def test_passport_subset_and_validation(karate):
    res = passport(karate, patterns=["communities"], n_null=3)
    assert len(res) == 1 and res[0].pattern == "communities"
    assert res[0].verdict == "accepted"
    with pytest.raises(ValueError):
        passport(karate, patterns=["bogus"])


def test_temporal_growth_series():
    g = nx.path_graph(6)                         # вузол i з'являється в момент i
    t = {v: float(v) for v in g}
    t.pop(5)                                      # вузол без дати відкидається
    n, m = temporal_growth_series(g, t, n_points=5, start_frac=0.0)
    assert n[-1] == 5 and m[-1] == 4
    assert np.all(m == n - 1)                     # префікс шляху — шлях
    d = densification(g, node_time=t, n_points=5)
    assert d["method"] == "temporal" and 1.0 < d["a"] < 1.6


# --- єдина семантика статусів (T1, T2, T5) ---

NAN = float("nan")


def test_community_verdict_branches():
    strong, weak = {"Q": 0.6}, {"Q": 0.1}
    assert community_verdict(strong, 5.0) == "accepted"
    assert community_verdict(weak, 5.0) == "inconclusive"       # ефект нижче порогу
    assert community_verdict(strong, 1.0) == "inconclusive"     # H0 не відхилено
    assert community_verdict(strong, -3.0) == "rejected"        # значуще нижче нуля
    assert community_verdict(strong, NAN) == "inconclusive"


def test_hierarchy_verdict_branches():
    pos = {"alpha_ci": (0.2, 0.6)}
    assert hierarchy_verdict(pos, 5.0) == "accepted"
    assert hierarchy_verdict(pos, 1.0) == "inconclusive"         # H0 не відхилено
    assert hierarchy_verdict(pos, -3.0) == "rejected"            # C̄ нижча за нуль
    assert hierarchy_verdict({"alpha_ci": (-0.4, -0.1)}, 5.0) == "rejected"
    assert hierarchy_verdict({"alpha_ci": (-0.1, 0.3)}, 5.0) == "inconclusive"
    assert hierarchy_verdict({"alpha_ci": (NAN, NAN)}, 5.0) == "inconclusive"


def test_assortativity_verdict_branches():
    assert assortativity_verdict({"r_ci": (0.10, 0.20)}, 5.0) == "accepted"
    assert assortativity_verdict({"r_ci": (-0.30, -0.20)}, -5.0) == "accepted"
    assert assortativity_verdict({"r_ci": (0.10, 0.20)}, 1.0) == "inconclusive"
    # Еквівалентність нулю: ДІ всередині (−0.05; 0.05)
    assert assortativity_verdict({"r_ci": (-0.02, 0.03)}, 0.5) == "rejected"
    # ДІ містить 0, але ширший за зону еквівалентності — невизначено, а не «відхилено»
    assert assortativity_verdict({"r_ci": (-0.10, 0.08)}, 0.5) == "inconclusive"
    assert assortativity_verdict({"r_ci": (NAN, NAN)}, 0.5) == "inconclusive"


def test_core_verdict_branches():
    assert core_verdict(3.0) == "accepted"
    assert core_verdict(1.5) == "inconclusive"
    assert core_verdict(-2.5) == "rejected"
    assert core_verdict(NAN) == "inconclusive"


def test_densification_verdict_requires_temporal():
    d = {"a_ci": (1.2, 1.4), "method": "temporal"}
    assert densification_verdict(d) == "accepted"
    assert densification_verdict({**d, "a_ci": (0.7, 0.9)}) == "rejected"
    assert densification_verdict({**d, "a_ci": (0.9, 1.1)}) == "inconclusive"
    assert densification_verdict({**d, "method": "bfs"}) == "inconclusive"
    assert densification_verdict({"a_ci": (1.2, 1.4)}) == "inconclusive"


def test_scale_free_needs_heavy_tail():
    not_better = {"exponential": Comparison("exponential", 5.0, 0.5),
                  "lognormal": Comparison("lognormal", 1.0, 0.6)}
    # p_gof ≥ 0.1, але важкий хвіст не доведено → лише «модель не відхилено»
    assert heavy_tail_verdicts(0.5, not_better) == ("inconclusive", "inconclusive")
    good = {**not_better, "exponential": Comparison("exponential", 50.0, 0.001)}
    assert heavy_tail_verdicts(0.5, good) == ("accepted", "accepted")
    worse = {**good, "lognormal": Comparison("lognormal", -10.0, 0.01)}
    assert heavy_tail_verdicts(0.5, worse) == ("accepted", "inconclusive")
    assert heavy_tail_verdicts(0.01, good) == ("accepted", "rejected")


def test_lognormal_degrees_not_scale_free():
    rng = np.random.default_rng(7)
    x = np.maximum(1, np.round(np.exp(rng.normal(1.5, 1.0, 5000)))).astype(np.int64)
    fit = fit_power_law(x, max_candidates=30)
    p = gof_pvalue(x, fit, n_boot=20, seed=1, max_candidates=15)
    _, sf = heavy_tail_verdicts(p, compare_alternatives(x, fit))
    assert sf != "accepted"


# --- ядро–периферія (T3) ---

def _brute_cp(G: nx.Graph) -> float:
    g = to_igraph(G)
    A = nx.to_numpy_array(G, weight=None)
    n = len(A)
    core, deg = np.array(g.coreness()), np.array(g.degree())
    order = np.lexsort((np.arange(n), -deg, -core))
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    iu = np.triu_indices(n, 1)
    lo = np.minimum(rank[iu[0]], rank[iu[1]])
    return max(np.corrcoef(A[iu], (lo < c).astype(float))[0, 1] for c in range(1, n - 1))


def test_core_periphery_fit_matches_brute_force(karate):
    res = core_periphery_fit(to_igraph(karate))
    assert res["cp_corr"] == pytest.approx(_brute_cp(karate))
    assert res["cp_core_frac"] == pytest.approx(res["cp_core_size"] / 34)
    star = nx.star_graph(9)                       # ідеальне ядро–периферія: ядро = центр
    s = core_periphery_fit(to_igraph(star))
    assert s["cp_corr"] == pytest.approx(1.0) and s["cp_core_size"] == 1
    assert np.isnan(core_periphery_fit(to_igraph(nx.empty_graph(5)))["cp_corr"])


def test_core_periphery_detected_vs_null():
    import random

    import igraph as ig
    ig.set_random_number_generator(random.Random(0))
    sbm = ig.Graph.SBM([[0.3, 0.03], [0.03, 0.0]], [60, 540])
    ig.set_random_number_generator(random)
    G = nx.Graph(sbm.get_edgelist())
    z_cp = null_zscores(G, cp_stats, "edge_swap", n_samples=6, seed=0)["cp_corr"]["z"]
    assert core_verdict(z_cp) == "accepted"
    er = nx.gnm_random_graph(600, 3000, seed=0)
    z_er = null_zscores(er, cp_stats, "edge_swap", n_samples=6, seed=0)["cp_corr"]["z"]
    assert core_verdict(z_er) != "accepted"


def test_passport_cp_fallback_without_cp_in_null_z(karate):
    stale = {"k_max": {"z": 5.0}}                 # старий nulls.csv без cp_corr
    res = passport(karate, patterns=["core_periphery"], null_z=stale, n_null=4)
    params = res[0].params
    assert {"k_max", "top_core_share", "cp_corr", "cp_core_frac", "z_cp"} <= set(params)
    assert np.isfinite(params["z_cp"])
