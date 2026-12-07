import networkx as nx
import numpy as np
import pandas as pd
import pytest
import yaml

from pps._csr import to_csr
from pps.estimation import (
    design_pi,
    empirical_pi,
    has_design,
    ht_estimates,
    inclusion_counts,
    local_clustering,
    local_triangles,
    naive_pi,
    stratified_pi,
    true_values,
    weighted_ks,
    weighted_triangles,
)
from pps.experiments import run_baselines as rb
from pps.experiments import run_estimators as re_
from pps.metrics.distances import ks_distance
from pps.samplers import get_sampler
from pps.samplers.pps import get_profile


@pytest.fixture(scope="module")
def graph():
    return nx.powerlaw_cluster_graph(400, 3, 0.4, seed=1)


def _idx(G, S):
    pos = {v: i for i, v in enumerate(G.nodes())}
    return np.array([pos[v] for v in S.nodes()], dtype=np.int64)


def test_weighted_triangles_matches_networkx(graph):
    a = to_csr(graph).matrix()
    t = sum(nx.triangles(graph).values()) / 3
    assert weighted_triangles(a, np.ones(a.shape[0])) == pytest.approx(t)
    # Вага 2 на всіх вузлах → кожен трикутник дає 8
    assert weighted_triangles(a, np.full(a.shape[0], 2.0)) == pytest.approx(8 * t)
    assert true_values(a)["triangles"] == pytest.approx(t)
    tri = local_triangles(a)
    nxt = nx.triangles(graph)
    assert np.allclose(tri, [nxt[v] for v in graph.nodes()])
    c = local_clustering(to_csr(graph).degrees.astype(float), tri)
    assert np.allclose(c, [nx.clustering(graph, v) for v in graph.nodes()])
    assert true_values(a)["avg_clustering"] == pytest.approx(nx.average_clustering(graph))


def test_weighted_ks_equal_weights_is_ks():
    rng = np.random.default_rng(0)
    x, ref = rng.integers(1, 20, 50), rng.integers(1, 30, 200)
    assert weighted_ks(x, np.ones(50), ref) == pytest.approx(ks_distance(x, ref))
    assert weighted_ks(ref, np.ones(200), ref) == pytest.approx(0.0)
    # Вага, зосереджена на найменшому значенні, зсуває розподіл
    assert weighted_ks(np.array([1.0, 30.0]), np.array([1.0, 0.0]), ref) > 0.5
    assert weighted_ks(np.array([]), np.array([]), ref) == 1.0


def test_ht_full_sample_is_exact(graph):
    a = to_csr(graph).matrix()
    deg = to_csr(graph).degrees
    idx = np.arange(graph.number_of_nodes())
    est = ht_estimates(a, idx, np.ones(len(idx)), deg, local_triangles(a))
    truth = true_values(a)
    for k in ("n", "m", "mean_degree", "triangles", "triangles_sub", "avg_clustering"):
        assert est[k] == pytest.approx(truth[k])
    assert est["ks_degree"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        ht_estimates(a, idx[:3], np.array([0.5, 0.0, 1.0]), deg, deg)


def test_design_pi_shapes_and_values(graph):
    csr = to_csr(graph)
    deg, m, n = csr.degrees, graph.number_of_edges(), csr.n
    idx = np.arange(0, n, 4)
    assert np.allclose(design_pi("random_node", idx, deg, m, 0.1), len(idx) / n)
    rw = design_pi("random_walk", idx, deg, m, 0.1)
    assert np.all((rw > 0) & (rw <= 1))
    free = rw < 1                                            # без обрізання до 1 — ∝ d_i
    assert np.allclose(rw[free] / deg[idx][free], len(idx) / (2 * m))
    assert np.all(deg[idx][~free] >= 2 * m / len(idx))
    re = design_pi("random_edge", idx, deg, m, 0.1)
    assert np.allclose(re, 1 - 0.9 ** deg[idx])
    assert design_pi("forest_fire", idx, deg, m, 0.1) is None
    assert not has_design("forest_fire") and has_design("pps_nocorr")
    strata = np.arange(n) % 2
    p = design_pi("pps", idx, deg, m, 0.1, strata)
    # idx — лише парні позиції → страта 0 повністю представлена на 1/2
    assert np.allclose(p, len(idx) / (n / 2))
    with pytest.raises(ValueError):
        design_pi("pps", idx, deg, m, 0.1)
    assert np.allclose(naive_pi(5, 0.04), 0.2)


def test_stratified_pi():
    cells = np.array([0, 0, 0, 0, 1, 1, 2])
    p = stratified_pi(np.array([0, 1, 4]), cells)
    assert np.allclose(p, [0.5, 0.5, 0.5])
    assert len(stratified_pi(np.zeros(0, dtype=np.int64), cells)) == 0


def test_pps_poststrat_fixes_degree_bias(graph):
    """Страти семплера (спільноти) не прибирають зсув за степенем; клітинки «спільнота ×
    степінь» — прибирають (E5)."""
    gp1, gp6 = get_profile(graph, n_deg_bins=1), get_profile(graph, n_deg_bins=6)
    tri = local_triangles(gp1.adj)
    err_d, err_p = [], []
    for s in range(10):
        idx = _idx(graph, get_sampler("pps")(graph, 0.1, s))
        pd_ = design_pi("pps", idx, gp1.degree, gp1.m, 0.1, gp1.strata)
        pp = stratified_pi(idx, gp6.strata)
        true = gp1.degree.mean()
        err_d.append(ht_estimates(gp1.adj, idx, pd_, gp1.degree, tri)["mean_degree"] / true - 1)
        err_p.append(ht_estimates(gp1.adj, idx, pp, gp1.degree, tri)["mean_degree"] / true - 1)
    assert abs(np.mean(err_p)) < abs(np.mean(err_d))


def test_empirical_pi_and_counts():
    c = inclusion_counts([np.array([0, 1]), np.array([1, 2])], 4)
    assert c.tolist() == [1, 2, 1, 0]
    assert np.allclose(empirical_pi(c, 2, np.array([1, 3])), [1.0, 1 / 3])
    with pytest.raises(ValueError):
        empirical_pi(c, 0, np.array([0]))


def test_ht_corrects_random_walk_degree_bias(graph):
    """RW переважно бере вузли з великим степенем: наївне середнє завищене, HT — ні."""
    csr = to_csr(graph)
    a, deg, m = csr.matrix(), csr.degrees, graph.number_of_edges()
    tri = local_triangles(a)
    true_mean = deg.mean()
    naive, ht = [], []
    for s in range(30):
        idx = _idx(graph, get_sampler("random_walk")(graph, 0.1, s))
        naive.append(ht_estimates(a, idx, naive_pi(len(idx), 0.1), deg, tri)["mean_degree"])
        pi = design_pi("random_walk", idx, deg, m, 0.1)
        ht.append(ht_estimates(a, idx, pi, deg, tri)["mean_degree"])
    assert np.mean(naive) > 1.2 * true_mean
    assert abs(np.mean(ht) - true_mean) < abs(np.mean(naive) - true_mean) / 2


def test_pps_design_pi_uses_profile_strata(graph):
    gp = get_profile(graph, n_deg_bins=1)   # страти семплера pps
    idx = _idx(graph, get_sampler("pps")(graph, 0.1, 0))
    pi = design_pi("pps", idx, gp.degree, gp.m, 0.1, gp.strata)
    est = ht_estimates(gp.adj, idx, pi, gp.degree, local_triangles(gp.adj))
    # Пост-стратифікація: n̂ = Σ_h N_h за стратами, представленими у вибірці
    present = np.unique(gp.strata[idx])
    assert est["n"] == pytest.approx(gp.stratum_sizes[present].sum())
    assert est["n"] <= graph.number_of_nodes()


def test_run_estimators_small(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    nx.write_edgelist(nx.powerlaw_cluster_graph(150, 3, 0.3, seed=0), raw / "toy.txt",
                      data=False)
    monkeypatch.setattr(rb, "RAW", raw)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"seed": 42, "datasets": ["toy"]}), encoding="utf-8")
    out = tmp_path / "e.csv"
    args = ["--config", str(cfg), "--out", str(out), "--rhos", "0.1", "--runs", "2",
            "--pilot", "3", "--methods", "random_node", "forest_fire", "pps"]
    re_.main(args)
    df = pd.read_csv(out)
    assert list(df.columns) == re_.columns()
    # RN і PPS: 4 типи π; FF — без design
    assert len(df) == 2 * (4 + 3 + 4)
    assert set(df[df.method == "forest_fire"].pi) == {"naive", "poststrat", "empirical"}
    assert set(df.seed) == {42, 43}
    rn = df[(df.method == "random_node") & (df.pi == "design")]
    assert np.allclose(rn.err_n, 0.0)                    # π = |S|/n → n̂ = n точно
    long = re_.report(df)["long"]
    assert {"rmse_n", "bias_triangles", "ks_degree"} <= set(long.columns)
    # --resume не дублює вже пораховані датасети
    re_.main([*args, "--resume"])
    assert len(pd.read_csv(out)) == len(df)
    # ... а неповний датасет (перерваний запуск) видаляє й перераховує
    df.iloc[:5].to_csv(out, index=False)
    re_.main([*args, "--resume"])
    df2 = pd.read_csv(out)
    assert len(df2) == len(df)
    pd.testing.assert_frame_equal(df2.drop(columns="ks_degree"), df.drop(columns="ks_degree"))
    assert re_.complete_datasets(tmp_path / "none.csv", 1) == set()


def test_pattern_estimates_exact_on_full_graph():
    import networkx as nx

    from pps.estimation import PATTERN_TARGETS, local_triangles, pattern_estimates
    from pps.patterns.assort import degree_correlations
    from pps.patterns.clustering_degree import hierarchy_exponent
    from pps.patterns.powerlaw_fit import fit_power_law

    g = nx.powerlaw_cluster_graph(600, 3, 0.4, seed=1)
    a = nx.to_scipy_sparse_array(g, nodelist=list(g), format="csr", weight=None)
    deg = np.asarray(a.sum(axis=1)).ravel()
    tri = local_triangles(a)
    idx = np.arange(len(deg))
    est = pattern_estimates(a, idx, np.ones(len(idx)), deg, tri)
    assert set(est) == set(PATTERN_TARGETS)
    assert est["gamma"] == pytest.approx(fit_power_law(deg).gamma)
    assert est["C_avg"] == pytest.approx(nx.average_clustering(g))
    assert est["alpha"] == pytest.approx(hierarchy_exponent(g)["alpha"])
    dc = degree_correlations(g)
    assert est["r"] == pytest.approx(dc["r"])
    assert est["mu"] == pytest.approx(dc["mu"])
    # Ваги, кратні константі, не змінюють оцінок
    est2 = pattern_estimates(a, idx, 3.0 * np.ones(len(idx)), deg, tri)
    assert est2 == pytest.approx(est)
    assert all(np.isnan(v) for v in pattern_estimates(a, idx[:2], np.ones(2), deg, tri).values())
