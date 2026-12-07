"""Корпус графів (configs/corpus.yaml): опис, шляхи до файлів, завантаження."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import yaml

from pps.data import load_edgelist, load_node_dates

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "configs" / "corpus.yaml"
RAW = ROOT / "data" / "raw"


@dataclass(frozen=True)
class CorpusEntry:
    name: str
    domain: str
    file: str
    dates: str | None = None
    large: bool = False
    url: str | None = None      # якщо файл не в корені SNAP data/

    def files(self) -> list[str]:
        return [self.file] + ([self.dates] if self.dates else [])


def load_corpus(
    path: str | Path = DEFAULT_CORPUS, names: list[str] | None = None, large: bool = False
) -> list[CorpusEntry]:
    """Записи корпусу; names — вибрані графи (тоді large ігнорується), інакше всі не-large."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    entries = [CorpusEntry(**g) for g in cfg["graphs"]]
    if names:
        known = {e.name: e for e in entries}
        missing = [n for n in names if n not in known]
        if missing:
            raise ValueError(f"Немає в корпусі: {missing}")
        return [known[n] for n in names]
    return [e for e in entries if large or not e.large]


def load_entry(
    entry: CorpusEntry, raw: Path | None = None
) -> tuple[nx.Graph, dict[int, float] | None]:
    """Граф (найбільша компонента) і, якщо є, дати вузлів у тих самих ID (raw — data/raw)."""
    raw = raw if raw is not None else RAW
    path = raw / entry.file
    if not path.exists():
        raise FileNotFoundError(f"{path} не знайдено; запустіть scripts/download_data.py --corpus")
    if entry.dates is None:
        return load_edgelist(path), None
    G = load_edgelist(path, relabel=False)
    dates = load_node_dates(raw / entry.dates)
    return G, {v: dates[v] for v in G.nodes() if v in dates}
