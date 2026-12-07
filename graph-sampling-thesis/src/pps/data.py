"""Завантаження графів із файлів списку ребер (формат SNAP) і часових міток вузлів."""
from __future__ import annotations

import gzip
from datetime import date
from pathlib import Path

import networkx as nx


def load_edgelist(path: str | Path, largest_cc: bool = True, relabel: bool = True) -> nx.Graph:
    """Читає неорієнтований простий граф; за потреби лишає найбільшу компоненту.

    relabel=False зберігає ID вузлів із файлу (потрібно, щоб зіставити їх з датами).
    """
    g = nx.read_edgelist(str(path), comments="#", nodetype=int, create_using=nx.Graph)
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    if largest_cc and g.number_of_nodes() > 0:
        nodes = max(nx.connected_components(g), key=len)
        g = g.subgraph(nodes).copy()
    return nx.convert_node_labels_to_integers(g) if relabel else g


def load_node_dates(path: str | Path) -> dict[int, float]:
    """Дати вузлів SNAP (cit-HepPh-dates, cit-HepTh-dates): ID -> рік як дійсне число.

    Перехресні статті мають ID «11<справжній ID>» — беремо найранішу дату справжнього ID.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    out: dict[int, float] = {}
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sid, ds = line.split()[:2]
            if len(sid) == 9 and sid.startswith("11"):
                sid = sid[2:]
            d = date.fromisoformat(ds)
            t = d.year + (d.timetuple().tm_yday - 1) / 365.25
            key = int(sid)
            out[key] = min(out.get(key, t), t)
    return out
