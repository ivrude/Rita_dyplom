"""Завантаження графів із файлів списку ребер (формат SNAP)."""
from __future__ import annotations

from pathlib import Path

import networkx as nx


def load_edgelist(path: str | Path, largest_cc: bool = True) -> nx.Graph:
    """Читає неорієнтований простий граф; за потреби лишає найбільшу компоненту."""
    g = nx.read_edgelist(str(path), comments="#", nodetype=int, create_using=nx.Graph)
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    if largest_cc and g.number_of_nodes() > 0:
        nodes = max(nx.connected_components(g), key=len)
        g = g.subgraph(nodes).copy()
    return nx.convert_node_labels_to_integers(g)
