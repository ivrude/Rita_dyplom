"""Завантаження датасетів SNAP у data/raw.

    python scripts/download_data.py                 # 3 графи E1–E8
    python scripts/download_data.py --corpus        # + корпус E9–E11 (configs/corpus.yaml)
    python scripts/download_data.py --corpus --large
"""
import argparse
import urllib.error
import urllib.request
from pathlib import Path

import yaml

BASE = "https://snap.stanford.edu/data/"
FILES = ["ca-GrQc.txt.gz", "email-Enron.txt.gz", "cit-HepPh.txt.gz"]
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CORPUS = ROOT / "configs" / "corpus.yaml"


def corpus_files(large: bool) -> list[str]:
    cfg = yaml.safe_load(CORPUS.read_text(encoding="utf-8"))
    out = []
    for g in cfg["graphs"]:
        if g.get("large") and not large:
            continue
        out.append(g["file"])
        if g.get("dates"):
            out.append(g["dates"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Завантаження датасетів SNAP")
    ap.add_argument("--corpus", action="store_true", help="також корпус configs/corpus.yaml")
    ap.add_argument("--large", action="store_true", help="разом із великими графами корпусу")
    args = ap.parse_args()
    files = list(FILES)
    if args.corpus:
        files += [f for f in corpus_files(args.large) if f not in files]
    RAW.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in files:
        dst = RAW / name
        if dst.exists():
            print(f"skip {name}")
            continue
        print(f"download {name}")
        try:
            urllib.request.urlretrieve(BASE + name, dst)
        except urllib.error.URLError as exc:
            print(f"  помилка: {exc}")
            dst.unlink(missing_ok=True)
            failed.append(name)
    if failed:
        raise SystemExit(f"Не завантажено: {failed}")


if __name__ == "__main__":
    main()
