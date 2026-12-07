"""Етап 5 PPS: компактне зберігання подання — CSR + різницеве кодування (varint).

Формат (для неорієнтованого графа зберігаються обидва напрямки, щоб доступ до сусідів
був прямим):
1. перенумерація вузлів (order: "none" — порядок G, "bfs" — обхід у ширину від вузла з
   найбільшим степенем, "degree" — за спаданням степеня): близькі вузли отримують близькі
   номери, тож різниці між сусідами малі;
2. списки сусідів сортуються; перший сусід кодується як zigzag(u − v), наступні — як
   різниця з попереднім мінус 1 (≥ 0);
3. кожне число — varint (LEB128: 7 біт на байт, старший біт — «далі є ще байт»);
4. степені — теж varint; індекс блоків — байтове зміщення кожного block-го вузла (uint32),
   щоб декодувати сусідів вузла без читання всього файлу;
5. оригінальні ID вузлів (для подання S — підмножина ID G) у новій нумерації —
   zigzag-різниці сусідніх ID, varint.
"""
from __future__ import annotations

import gzip
from collections import deque
from dataclasses import dataclass

import networkx as nx
import numpy as np
from numba import njit

from pps._csr import to_csr

ORDERS = ("none", "bfs", "degree")


# --- varint ---

def varint_encode(values: np.ndarray) -> np.ndarray:
    """LEB128 для невід'ємних цілих (векторно); повертає масив uint8."""
    v = np.asarray(values, dtype=np.uint64)
    if len(v) == 0:
        return np.zeros(0, dtype=np.uint8)
    nbytes = np.ones(len(v), dtype=np.int64)
    t = v >> np.uint64(7)
    while np.any(t):
        nbytes += (t > 0)
        t = t >> np.uint64(7)
    out = np.zeros(int(nbytes.sum()), dtype=np.uint8)
    start = np.concatenate(([0], np.cumsum(nbytes)[:-1]))
    cur = v.copy()
    for k in range(int(nbytes.max())):
        active = nbytes > k
        pos = start[active] + k
        byte = (cur[active] & np.uint64(0x7F)).astype(np.uint8)
        more = nbytes[active] > k + 1
        out[pos] = byte | (more.astype(np.uint8) << 7)
        cur[active] = cur[active] >> np.uint64(7)
    return out


@njit(cache=True)
def _varint_decode(buf: np.ndarray, pos: int, count: int) -> tuple[np.ndarray, int]:
    out = np.empty(count, dtype=np.int64)
    for i in range(count):
        val = 0
        shift = 0
        while True:
            b = buf[pos]
            pos += 1
            val |= (np.int64(b) & 0x7F) << shift
            if b < 128:
                break
            shift += 7
        out[i] = val
    return out, pos


def varint_decode(buf: np.ndarray, count: int, pos: int = 0) -> tuple[np.ndarray, int]:
    """Декодує count чисел з позиції pos; повертає (числа, нова позиція)."""
    return _varint_decode(np.asarray(buf, dtype=np.uint8), pos, count)


def zigzag(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    return ((x << 1) ^ (x >> 63)).astype(np.uint64)


def unzigzag(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.int64)
    return (z >> 1) ^ -(z & 1)


# --- перенумерація ---

def node_order(indptr: np.ndarray, indices: np.ndarray, order: str) -> np.ndarray:
    """perm[new] = old: порядок вузлів для кодування."""
    n = len(indptr) - 1
    deg = np.diff(indptr)
    if order == "none":
        return np.arange(n)
    if order == "degree":
        return np.argsort(-deg, kind="stable")
    if order == "bfs":
        seen = np.zeros(n, dtype=bool)
        out: list[int] = []
        for s in np.argsort(-deg, kind="stable"):
            if seen[s]:
                continue
            seen[s] = True
            q = deque([int(s)])
            while q:
                x = q.popleft()
                out.append(x)
                nb = indices[indptr[x] : indptr[x + 1]]
                nb = nb[~seen[nb]]
                seen[nb] = True
                q.extend(nb.tolist())
        return np.asarray(out, dtype=np.int64)
    raise ValueError(f"order має бути одним із {ORDERS}, отримано {order!r}")


# --- кодування графа ---

@dataclass(frozen=True)
class EncodedGraph:
    n: int
    m: int
    block: int
    degrees: np.ndarray        # varint
    offsets: np.ndarray        # uint32: зміщення в payload кожного block-го вузла
    payload: np.ndarray        # varint-різниці сусідів
    ids: np.ndarray            # varint(zigzag(різниць)) оригінальних ID у новій нумерації

    def nbytes(self, with_ids: bool = True) -> int:
        size = len(self.degrees) + 4 * len(self.offsets) + len(self.payload) + 16
        return size + (len(self.ids) if with_ids else 0)

    def to_bytes(self) -> bytes:
        header = np.array([self.n, self.m, self.block, len(self.degrees), len(self.offsets),
                           len(self.payload)], dtype=np.uint32)
        return (header.tobytes() + self.degrees.tobytes() + self.offsets.tobytes()
                + self.payload.tobytes() + self.ids.tobytes())


def encode(G: nx.Graph, order: str = "bfs", block: int = 64) -> EncodedGraph:
    """Кодує G; новий номер вузла — його позиція в node_order.

    ID вузлів зберігаються в новому порядку як zigzag-різниці сусідніх ID (для «bfs» і
    «degree» послідовність не монотонна, тому zigzag).
    """
    csr = to_csr(G)
    n = csr.n
    perm = node_order(csr.indptr, csr.indices, order)
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)
    deg_new = csr.degrees[perm]
    indptr_new = np.concatenate(([0], np.cumsum(deg_new)))
    # Сусіди в новій нумерації, відсортовані всередині кожного списку
    owner = np.repeat(np.arange(n), deg_new)
    nbrs = np.concatenate([inv[csr.neighbors(int(p))] for p in perm]) if n else np.zeros(0, int)
    order_idx = np.lexsort((nbrs, owner))
    nbrs = nbrs[order_idx]
    first = np.zeros(len(nbrs), dtype=bool)
    first[indptr_new[:-1][deg_new > 0]] = True
    gaps = np.empty(len(nbrs), dtype=np.uint64)
    gaps[first] = zigzag(nbrs[first] - owner[first])
    rest = ~first
    gaps[rest] = (nbrs[rest] - np.concatenate(([0], nbrs[:-1]))[rest] - 1).astype(np.uint64)
    # Байтові довжини кодів → зміщення блоків
    codes = varint_encode(gaps)
    code_len = _varint_lengths(gaps)
    byte_end = np.concatenate(([0], np.cumsum(code_len)))
    node_start = byte_end[indptr_new[:-1]] if n else np.zeros(0, dtype=np.int64)
    offsets = node_start[::block].astype(np.uint32)
    ids = _encode_ids([csr.nodes[p] for p in perm])
    return EncodedGraph(n, G.number_of_edges(), block, varint_encode(deg_new), offsets, codes,
                        ids)


def _varint_lengths(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.uint64)
    out = np.ones(len(v), dtype=np.int64)
    t = v >> np.uint64(7)
    while np.any(t):
        out += (t > 0)
        t = t >> np.uint64(7)
    return out


def _encode_ids(ids: list) -> np.ndarray:
    try:
        arr = np.asarray(ids, dtype=np.int64)
    except (TypeError, ValueError):
        raise ValueError("ID вузлів мають бути цілими (як у графах SNAP)") from None
    return varint_encode(zigzag(np.diff(np.concatenate(([0], arr)))))


def decode_ids(enc: EncodedGraph) -> np.ndarray:
    z, _ = varint_decode(enc.ids, enc.n)
    return np.cumsum(unzigzag(z))


@njit(cache=True)
def _neighbors(payload: np.ndarray, p: int, skip: int, deg_v: int,
               v: int) -> np.ndarray:  # pragma: no cover - компілюється numba
    for _ in range(skip):                  # коди сусідів попередніх вузлів блоку
        while payload[p] >= 128:
            p += 1
        p += 1
    out = np.empty(deg_v, dtype=np.int64)
    prev = 0
    for k in range(deg_v):
        val = 0
        shift = 0
        while True:
            b = payload[p]
            p += 1
            val |= (np.int64(b) & 0x7F) << shift
            if b < 128:
                break
            shift += 7
        prev = v + ((val >> 1) ^ -(val & 1)) if k == 0 else prev + val + 1
        out[k] = prev
    return out


class Decoder:
    """Довільний доступ до сусідів закодованого графа (нова нумерація 0..n−1).

    У пам'яті — розкодовані степені (n чисел) і їх префіксні суми; сусіди вузла v
    декодуються з payload, починаючи від зміщення його блоку.
    """

    def __init__(self, enc: EncodedGraph) -> None:
        self.enc = enc
        self.deg, _ = varint_decode(enc.degrees, enc.n)
        self.cum = np.concatenate(([0], np.cumsum(self.deg)))

    def neighbors(self, v: int) -> np.ndarray:
        e = self.enc
        b0 = (v // e.block) * e.block
        skip = int(self.cum[v] - self.cum[b0])
        return _neighbors(e.payload, int(e.offsets[v // e.block]), skip, int(self.deg[v]),
                          int(v))

    def to_graph(self) -> nx.Graph:
        """Повне декодування з оригінальними ID."""
        ids = decode_ids(self.enc)
        g = nx.Graph()
        g.add_nodes_from(ids.tolist())
        for v in range(self.enc.n):
            nb = self.neighbors(v)
            nb = nb[nb > v]
            g.add_edges_from((int(ids[v]), int(ids[u])) for u in nb)
        return g


# --- базові формати для порівняння ---

def edgelist_text(G: nx.Graph) -> bytes:
    return "".join(f"{u}\t{v}\n" for u, v in G.edges()).encode()


def baseline_sizes(G: nx.Graph) -> dict[str, int]:
    """Байти: текстовий список ребер, він же gzip, CSR int32 (indptr + indices + ID)."""
    text = edgelist_text(G)
    csr = to_csr(G)
    csr_bytes = 4 * (len(csr.indptr) + len(csr.indices)) + 8 * csr.n
    return {"edgelist_txt": len(text), "edgelist_gzip": len(gzip.compress(text, 9)),
            "csr_int32": csr_bytes}
