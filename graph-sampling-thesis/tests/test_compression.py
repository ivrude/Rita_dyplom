import networkx as nx
import numpy as np
import pytest

from pps._csr import to_csr
from pps.compression import (
    ORDERS,
    Decoder,
    baseline_sizes,
    decode_ids,
    encode,
    node_order,
    unzigzag,
    varint_decode,
    varint_encode,
    zigzag,
)


def test_varint_roundtrip_and_sizes():
    vals = np.array([0, 1, 127, 128, 300, 16383, 16384, 2**40])
    buf = varint_encode(vals)
    assert len(buf) == 1 + 1 + 1 + 2 + 2 + 2 + 3 + 6
    out, pos = varint_decode(buf, len(vals))
    assert (out == vals).all() and pos == len(buf)
    assert len(varint_encode(np.zeros(0))) == 0


def test_zigzag():
    x = np.array([0, -1, 1, -2, 2, -(2**40)])
    assert (zigzag(x) == np.array([0, 1, 2, 3, 4, 2**41 - 1], dtype=np.uint64)).all()
    assert (unzigzag(zigzag(x)) == x).all()


@pytest.mark.parametrize("order", ORDERS)
def test_node_order_is_permutation(order):
    g = nx.disjoint_union(nx.path_graph(5), nx.star_graph(4))
    csr = to_csr(g)
    perm = node_order(csr.indptr, csr.indices, order)
    assert sorted(perm.tolist()) == list(range(g.number_of_nodes()))
    with pytest.raises(ValueError):
        node_order(csr.indptr, csr.indices, "bogus")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("block", [1, 7, 64])
def test_encode_decode_roundtrip(order, block):
    g = nx.relabel_nodes(nx.powerlaw_cluster_graph(300, 3, 0.4, seed=1),
                         lambda v: 10_000 + 7 * v)
    g.add_node(5)                                       # ізольований вузол
    enc = encode(g, order=order, block=block)
    ids = decode_ids(enc)
    assert sorted(ids.tolist()) == sorted(g.nodes())
    dec = Decoder(enc)
    pos = {int(x): i for i, x in enumerate(ids)}
    for v in g.nodes():
        nb = dec.neighbors(pos[v])
        assert sorted(int(ids[u]) for u in nb) == sorted(g.neighbors(v))
    h = dec.to_graph()
    assert set(map(frozenset, h.edges())) == set(map(frozenset, g.edges()))
    assert len(enc.to_bytes()) == enc.nbytes() + 8


def test_compression_beats_baselines():
    g = nx.powerlaw_cluster_graph(2000, 4, 0.5, seed=0)
    base = baseline_sizes(g)
    assert base["edgelist_gzip"] < base["edgelist_txt"]
    bfs = encode(g, "bfs").nbytes()
    assert bfs < base["csr_int32"] / 2          # варіант без довільного доступу (gzip) —
                                                # порівнюється в E7, не тут
