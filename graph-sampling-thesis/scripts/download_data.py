"""Завантаження малих датасетів SNAP у data/raw."""
import urllib.request
from pathlib import Path

BASE = "https://snap.stanford.edu/data/"
FILES = ["ca-GrQc.txt.gz", "email-Enron.txt.gz", "cit-HepPh.txt.gz"]
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dst = RAW / name
        if dst.exists():
            print(f"skip {name}")
            continue
        print(f"download {name}")
        urllib.request.urlretrieve(BASE + name, dst)


if __name__ == "__main__":
    main()
