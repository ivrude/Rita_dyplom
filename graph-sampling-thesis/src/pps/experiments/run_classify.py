"""E11: чи розрізняє паспорт закономірностей типи графів (гіпотеза H1).

1) Синтетичний корпус (pps.patterns.synthetic: er, ba, hk, ws, lfr × розміри) → паспорт
   кожного графа → results/tables/synthetic_patterns.csv (кешується, --resume);
2) ознаки — масштабно-нейтральні параметри паспорта (FEATURES); класифікатор — випадковий
   ліс; повторна стратифікована 5-кратна перехресна перевірка; порівняння: повний профіль
   проти лише розподілу степенів (DEGREE_ONLY) проти найчастішого класу; перенесення за
   розміром: навчання на менших графах, перевірка на найбільших;
3) реальні графи (patterns.csv з E9): найближчий механізм (ймовірності класів), PCA
   синтетичних і реальних графів, ієрархічна кластеризація реальних графів.

    python -m pps.experiments.run_classify --jobs 2
    python -m pps.experiments.run_classify --report          # лише аналіз наявних CSV
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from pps.patterns import passport, passport_frame
from pps.patterns.synthetic import CLASSES, SyntheticGraph, generate, synthetic_specs

ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
SYNTH_OUT = TABLES / "synthetic_patterns.csv"
REAL_IN = TABLES / "patterns.csv"

FEATURES: tuple[str, ...] = (
    "gamma", "ks_pl", "tail_share", "R_exp", "R_logn",          # розподіл степенів
    "log_C_ratio", "lambda_L", "C",                              # малосвітовість
    "alpha", "C_avg",                                            # ієрархічність
    "r", "mu",                                                   # кореляції степенів
    "Q", "largest_share",                                        # спільноти
    "k_max_norm", "top_core_share",                              # k-ядра (описово)
    "cp_corr", "cp_core_frac",                                   # ядро–периферія (BE)
)
DEGREE_ONLY: tuple[str, ...] = ("gamma", "ks_pl", "tail_share", "R_exp", "R_logn")
CLASS_LABELS = {"er": "Ердеш–Реньї", "ba": "Барабаші–Альберт", "hk": "Holme–Kim",
                "ws": "Ваттс–Строгац", "lfr": "LFR"}
# Референсна категорійна палітра (слоти 1–5 у фіксованому порядку) + форма маркера
CLASS_STYLE = {
    "er": ("#257de0", "o"), "ba": ("#f47230", "s"), "hk": ("#00b894", "^"),
    "ws": ("#f2a600", "D"), "lfr": ("#ee7fac", "v"),
}
REAL_COLOR = "#2b2b2b"


# --- ознаки ---

def feature_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Довга таблиця паспортів (з колонками n, m) → широка таблиця ознак FEATURES."""
    wide = frame[frame["pattern"] != "scale_free"].pivot_table(
        index="dataset", columns=["pattern", "param"], values="value", aggfunc="first")

    def col(p: str, k: str) -> pd.Series:
        key = (p, k)
        return wide[key] if key in wide.columns else pd.Series(np.nan, index=wide.index)

    nm = frame.groupby("dataset")[["n", "m"]].first().reindex(wide.index)
    n_tail = col("heavy_tail", "n_tail").replace(0, np.nan)
    k_mean = 2 * nm["m"] / nm["n"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pd.DataFrame({
            "gamma": col("heavy_tail", "gamma"),
            "ks_pl": col("heavy_tail", "ks"),
            "tail_share": n_tail / nm["n"],
            "R_exp": col("heavy_tail", "R_exponential") / n_tail,
            "R_logn": col("heavy_tail", "R_lognormal") / n_tail,
            "log_C_ratio": np.log10(col("small_world", "gamma_C")),
            "lambda_L": col("small_world", "lambda_L"),
            "C": col("small_world", "C"),
            "alpha": col("hierarchy", "alpha"),
            "C_avg": col("hierarchy", "C_avg"),
            "r": col("assortativity", "r"),
            "mu": col("assortativity", "mu"),
            "Q": col("communities", "Q"),
            "largest_share": col("communities", "largest_share"),
            "k_max_norm": col("core_periphery", "k_max") / k_mean,
            "top_core_share": col("core_periphery", "top_core_share"),
            "cp_corr": col("core_periphery", "cp_corr"),
            "cp_core_frac": col("core_periphery", "cp_core_frac"),
        })
    return out.replace([np.inf, -np.inf], np.nan)[list(FEATURES)]


N_TREES = 300


def make_model(seed: int, n_trees: int | None = None) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        RandomForestClassifier(n_estimators=n_trees or N_TREES, random_state=seed, n_jobs=1),
    )


# --- синтетичний корпус ---

def synth_one(
    spec: SyntheticGraph, n_null: int, n_boot: int, n_sources: int
) -> tuple[pd.DataFrame, float]:
    t0 = time.perf_counter()
    G, params = generate(spec)
    res = passport(G, seed=spec.seed % 100_000, n_null=n_null, n_boot=n_boot,
                   n_sources=n_sources)
    frame = passport_frame(res, dataset=spec.name, domain=spec.cls, size=spec.n,
                           n=G.number_of_nodes(), m=G.number_of_edges(),
                           gen_params=";".join(f"{k}={v:.4g}" for k, v in params.items()))
    return frame, time.perf_counter() - t0


def build_synthetic(
    specs: list[SyntheticGraph], out: Path, jobs: int, resume: bool,
    n_null: int, n_boot: int, n_sources: int,
) -> pd.DataFrame:
    done: set[str] = set()
    if resume and out.exists():
        done = set(pd.read_csv(out)["dataset"])
    elif out.exists():
        out.unlink()
    todo = [s for s in specs if s.name not in done]
    print(f"Синтетичний корпус: {len(specs)} графів, лишилось {len(todo)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(i: int, frame: pd.DataFrame, elapsed: float, name: str) -> None:
        frame.to_csv(out, mode="a", header=not out.exists(), index=False)
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} ({name}: {elapsed:.1f} с)", flush=True)

    task = (n_null, n_boot, n_sources)
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            futs = {ex.submit(synth_one, s, *task): s.name for s in todo}
            for i, f in enumerate(as_completed(futs), 1):
                save(i, *f.result(), futs[f])
    else:
        for i, s in enumerate(todo, 1):
            save(i, *synth_one(s, *task), s.name)
    frame = pd.read_csv(out)
    return frame[frame["dataset"].isin({s.name for s in specs})]


# --- аналіз ---

def cross_validate(
    X: pd.DataFrame, y: pd.Series, features: Sequence[str], seed: int, n_repeats: int = 10,
    n_trees: int | None = None,
) -> dict[str, Any]:
    """Повторна 5-кратна CV: точність (середнє ± ст. відх.), сумарна матриця помилок."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    labels = sorted(y.unique(), key=lambda c: CLASSES.index(c) if c in CLASSES else 99)
    acc, bacc = [], []
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    imp = np.zeros(len(features))
    for k, (tr, te) in enumerate(cv.split(X, y)):
        model = make_model(seed + k, n_trees)
        model.fit(X.iloc[tr][list(features)], y.iloc[tr])
        pred = model.predict(X.iloc[te][list(features)])
        acc.append(accuracy_score(y.iloc[te], pred))
        bacc.append(balanced_accuracy_score(y.iloc[te], pred))
        cm += confusion_matrix(y.iloc[te], pred, labels=labels)
        imp += model[-1].feature_importances_
    return {"accuracy": float(np.mean(acc)), "accuracy_std": float(np.std(acc)),
            "balanced_accuracy": float(np.mean(bacc)), "labels": labels, "confusion": cm,
            "importance": pd.Series(imp / (k + 1), index=list(features))}


def majority_accuracy(y: pd.Series) -> float:
    return float(y.value_counts(normalize=True).iloc[0])


def size_transfer(
    X: pd.DataFrame, y: pd.Series, size: pd.Series, features: Sequence[str], seed: int
) -> float:
    """Навчання на графах менших розмірів, точність на графах найбільшого розміру."""
    big = size == size.max()
    if big.all() or not big.any():
        return float("nan")
    model = make_model(seed).fit(X[~big][list(features)], y[~big])
    return float(accuracy_score(y[big], model.predict(X[big][list(features)])))


def analyze(
    synth: pd.DataFrame, real: pd.DataFrame | None, seed: int, out_dir: Path, fig_dir: Path,
    n_repeats: int = 10, n_trees: int | None = None,
) -> dict[str, pd.DataFrame]:
    X = feature_table(synth)
    meta = synth.groupby("dataset")[["domain", "size"]].first().reindex(X.index)
    y, size = meta["domain"], meta["size"]
    rows = []
    results = {}
    for name, feats in (("full", FEATURES), ("degree_only", DEGREE_ONLY)):
        res = cross_validate(X, y, feats, seed, n_repeats, n_trees)
        results[name] = res
        rows.append({"setting": f"cv5x{n_repeats}", "features": name, "n_features": len(feats),
                     "accuracy": res["accuracy"], "accuracy_std": res["accuracy_std"],
                     "balanced_accuracy": res["balanced_accuracy"]})
        rows.append({"setting": f"train<{size.max()},test={size.max()}", "features": name,
                     "n_features": len(feats),
                     "accuracy": size_transfer(X, y, size, feats, seed)})
    rows.append({"setting": f"cv5x{n_repeats}", "features": "majority", "n_features": 0,
                 "accuracy": majority_accuracy(y)})
    summary = pd.DataFrame(rows)
    full = results["full"]
    confusion = pd.DataFrame(full["confusion"], index=full["labels"], columns=full["labels"])
    importance = full["importance"].sort_values(ascending=False).rename("importance")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "classify.csv", index=False)
    confusion.to_csv(out_dir / "classify_confusion.csv")
    importance.to_csv(out_dir / "classify_importance.csv")
    tables = {"summary": summary, "confusion": confusion, "importance": importance.to_frame()}

    if real is not None and len(real):
        Xr = feature_table(real)
        domains = real.groupby("dataset")["domain"].first().reindex(Xr.index)
        model = make_model(seed).fit(X[list(FEATURES)], y)
        proba = pd.DataFrame(model.predict_proba(Xr[list(FEATURES)]), index=Xr.index,
                             columns=model.classes_)
        pred = proba.idxmax(axis=1).rename("nearest")
        clusters = cluster_real(Xr)
        real_tab = pd.concat([domains, pred, proba.round(3), clusters], axis=1)
        real_tab.to_csv(out_dir / "classify_real.csv")
        tables["real"] = real_tab
        pca = pca_table(X, y, Xr, domains)
        pca.to_csv(out_dir / "classify_pca.csv")
        tables["pca"] = pca
        plot_pca(pca, fig_dir / "e11_pca.png")
        plot_dendrogram(Xr, domains, fig_dir / "e11_real_dendrogram.png")
    return tables


def _standardize(train: pd.DataFrame, *others: pd.DataFrame) -> list[np.ndarray]:
    imp = SimpleImputer(strategy="median").fit(train)
    sc = StandardScaler().fit(imp.transform(train))
    return [sc.transform(imp.transform(d)) for d in (train, *others)]


def pca_table(
    X: pd.DataFrame, y: pd.Series, Xr: pd.DataFrame, domains: pd.Series
) -> pd.DataFrame:
    """PCA на синтетичних графах; реальні проєктуються в ті самі осі."""
    zs, zr = _standardize(X[list(FEATURES)], Xr[list(FEATURES)])
    pca = PCA(n_components=2, random_state=0).fit(zs)
    a, b = pca.transform(zs), pca.transform(zr)
    var = pca.explained_variance_ratio_
    syn = pd.DataFrame({"pc1": a[:, 0], "pc2": a[:, 1], "kind": "synthetic", "group": y.values},
                       index=X.index)
    rea = pd.DataFrame({"pc1": b[:, 0], "pc2": b[:, 1], "kind": "real",
                        "group": domains.values}, index=Xr.index)
    out = pd.concat([syn, rea])
    out["explained_pc1"], out["explained_pc2"] = float(var[0]), float(var[1])
    return out


def cluster_real(Xr: pd.DataFrame, n_clusters: int | None = None) -> pd.Series:
    """Ієрархічна кластеризація (Ward) реальних графів у стандартизованому просторі ознак."""
    from scipy.cluster.hierarchy import fcluster, linkage

    if len(Xr) < 3:
        return pd.Series(1, index=Xr.index, name="cluster")
    (z,) = _standardize(Xr[list(FEATURES)])
    k = n_clusters or max(2, min(6, len(Xr) // 2))
    labels = fcluster(linkage(z, method="ward"), t=k, criterion="maxclust")
    return pd.Series(labels, index=Xr.index, name="cluster")


def plot_pca(pca: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
    syn = pca[pca["kind"] == "synthetic"]
    for cls in CLASSES:
        part = syn[syn["group"] == cls]
        if part.empty:
            continue
        color, marker = CLASS_STYLE[cls]
        ax.scatter(part["pc1"], part["pc2"], s=22, c=color, marker=marker, alpha=0.75,
                   edgecolors="white", linewidths=0.5, label=CLASS_LABELS[cls])
    real = pca[pca["kind"] == "real"]
    ax.scatter(real["pc1"], real["pc2"], s=46, c=REAL_COLOR, marker="*",
               edgecolors="white", linewidths=0.6, label="реальні графи", zorder=3)
    for name, row in real.iterrows():
        ax.annotate(name, (row["pc1"], row["pc2"]), xytext=(4, 3),
                    textcoords="offset points", fontsize=7, color="#2b2b2b")
    v1, v2 = pca["explained_pc1"].iloc[0], pca["explained_pc2"].iloc[0]
    ax.set_xlabel(f"ГК 1 ({v1:.0%} дисперсії)")
    ax.set_ylabel(f"ГК 2 ({v2:.0%} дисперсії)")
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_dendrogram(Xr: pd.DataFrame, domains: pd.Series, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram, linkage

    if len(Xr) < 3:
        return
    (z,) = _standardize(Xr[list(FEATURES)])
    labels = [f"{n} ({d})" for n, d in zip(Xr.index, domains)]
    fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(Xr) + 1.2), dpi=150)
    dendrogram(linkage(z, method="ward"), labels=labels, orientation="right", ax=ax,
               color_threshold=0, above_threshold_color="#5a5a5a")
    ax.set_xlabel("відстань Ворда (стандартизовані ознаки паспорта)")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def report(tables: dict[str, pd.DataFrame]) -> None:
    print("\nE11: точність класифікації")
    print(tables["summary"].round(3).to_string(index=False))
    print("\nМатриця помилок (повний профіль, сума за CV)")
    print(tables["confusion"].to_string())
    print("\nВажливість ознак")
    print(tables["importance"].round(3).to_string())
    if "real" in tables:
        print("\nРеальні графи: найближчий механізм і кластер")
        print(tables["real"].to_string())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-class", type=int, default=10, help="графів на клас і розмір")
    ap.add_argument("--sizes", nargs="+", type=int, default=[1000, 2000, 5000])
    ap.add_argument("--classes", nargs="+", default=list(CLASSES), choices=list(CLASSES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-null", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=20)
    ap.add_argument("--n-sources", type=int, default=100)
    ap.add_argument("--cv-repeats", type=int, default=10, help="повторів 5-кратної CV")
    ap.add_argument("--trees", type=int, default=N_TREES, help="дерев у випадковому лісі")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--synthetic-out", type=Path, default=SYNTH_OUT)
    ap.add_argument("--real", type=Path, default=REAL_IN)
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    ap.add_argument("--fig-dir", type=Path, default=FIGURES)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report", action="store_true", help="без генерації: аналіз наявних CSV")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
    args = parse_args(argv)
    specs = synthetic_specs(args.per_class, tuple(args.sizes), args.seed, tuple(args.classes))
    if args.report:
        synth = pd.read_csv(args.synthetic_out)
    else:
        synth = build_synthetic(specs, args.synthetic_out, args.jobs, args.resume,
                                args.n_null, args.n_boot, args.n_sources)
    real = pd.read_csv(args.real) if args.real.exists() else None
    tables = analyze(synth, real, args.seed, args.out_dir, args.fig_dir, args.cv_repeats,
                     args.trees)
    if args.report:
        report(tables)
    return tables


if __name__ == "__main__":
    main()
