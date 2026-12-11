import networkx as nx
import numpy as np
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


# --- класи E14 (графи з відомими властивостями) ---

from pps.patterns.powerlaw_fit import fit_power_law
from pps.patterns.synthetic import (
    VALIDATION_CLASSES,
    powerlaw_degrees,
    rewire_to_assortativity,
)


@pytest.mark.parametrize("cls", VALIDATION_CLASSES[len(CLASSES):])
def test_generate_validation_class(cls):
    spec = next(s for s in synthetic_specs(1, (1000,), seed=2, classes=(cls,)))
    g, _ = generate(spec)
    assert nx.is_connected(g) and nx.number_of_selfloops(g) == 0
    assert g.number_of_nodes() >= 900
    g2, _ = generate(spec)
    assert set(g.edges()) == set(g2.edges())


def test_powerlaw_degrees_gamma_and_cutoff():
    rng = np.random.default_rng(0)
    deg = powerlaw_degrees(20000, 2.5, 3, 300, rng)
    assert deg.min() >= 3 and deg.max() <= 300
    assert fit_power_law(deg, k_min=3).gamma == pytest.approx(2.5, abs=0.1)


@pytest.mark.parametrize("cls,sign", [("assort_pos", 1), ("assort_neg", -1)])
def test_assortative_classes_reach_target(cls, sign):
    spec = synthetic_specs(1, (2000,), seed=0, classes=(cls,))[0]
    g, params = generate(spec)
    assert params["r_built"] == pytest.approx(sign * 0.25, abs=0.01)
    assert nx.degree_assortativity_coefficient(g) == pytest.approx(sign * 0.25, abs=0.05)


def test_rewire_preserves_degrees():
    g = nx.convert_node_labels_to_integers(nx.barabasi_albert_graph(500, 3, seed=1))
    h, r = rewire_to_assortativity(g, 0.1, seed=0)
    assert dict(h.degree()) == dict(g.degree())
    assert r == pytest.approx(nx.degree_assortativity_coefficient(h), abs=1e-9)


def test_cp_class_has_dense_core():
    spec = synthetic_specs(1, (1000,), seed=0, classes=("cp",))[0]
    _, params = generate(spec)
    assert params["p_cc"] > params["p_cp"] > params["p_pp"]
    assert params["core_size"] == 100
