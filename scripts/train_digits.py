"""MNIST digit recognition from classical-CV features.

Compares (all on the standard 60k/10k split):
  * raw-pixel k-NN                                (baseline)
  * 60-D hand-crafted features + from-scratch k-NN (re-implementation of A3)
  * same features + SVM (RBF) / HistGradientBoosting
  * feature ablation: drop one feature group at a time

Usage:  python scripts/train_digits.py [--limit N]
Writes docs/results/digits.json and docs/figures/digits_*.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from visionlab import digits

ROOT = Path(__file__).resolve().parents[1]


def load(limit):
    cache = ROOT / "data" / "mnist_cache.npz"
    if cache.exists():
        z = np.load(cache)
        X, y = z["X"], z["y"]
    else:
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff")
        X, y = X.astype(np.uint8), y.astype(int)
        np.savez_compressed(cache, X=X, y=y)
    Xtr, ytr, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]
    if limit:
        Xtr, ytr, Xte, yte = Xtr[:limit], ytr[:limit], Xte[: limit // 6], yte[: limit // 6]
    return Xtr.reshape(-1, 28, 28), ytr, Xte.reshape(-1, 28, 28), yte


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="use only the first N train images")
    a = ap.parse_args()
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)

    Xtr, ytr, Xte, yte = load(a.limit)
    print(f"train {Xtr.shape}  test {Xte.shape}")
    res = {"n_train": len(Xtr), "n_test": len(Xte), "models": {}}

    Ftr, t_tr = timed(lambda: digits.extract_batch(Xtr))
    Fte, t_te = timed(lambda: digits.extract_batch(Xte))
    res["feature_extraction_ms_per_image"] = round(1000 * (t_tr + t_te) / (len(Xtr) + len(Xte)), 3)
    print(f"features: {Ftr.shape}, {res['feature_extraction_ms_per_image']} ms/img")

    def record(name, pred, secs):
        acc = 100 * accuracy_score(yte, pred)
        res["models"][name] = {"accuracy": round(acc, 2), "seconds": round(secs, 1)}
        print(f"{name:42s} {acc:6.2f}%  ({secs:.1f}s)")
        return pred

    flat_tr, flat_te = Xtr.reshape(len(Xtr), -1).astype(np.float32), Xte.reshape(len(Xte), -1).astype(np.float32)
    p, s = timed(lambda: digits.KNN(7).fit(flat_tr, ytr).predict(flat_te))
    record("k-NN (k=7) on raw pixels", p, s)

    p, s = timed(lambda: digits.KNN(7).fit(Ftr, ytr).predict(Fte))
    knn_pred = record("k-NN (k=7) on 60 hand-crafted features", p, s)

    sc = StandardScaler().fit(Ftr)
    Str, Ste = sc.transform(Ftr), sc.transform(Fte)
    svm_pred = None
    p, s = timed(lambda: SVC(C=10, gamma="scale").fit(Str, ytr).predict(Ste))
    svm_pred = record("SVM (RBF) on 60 hand-crafted features", p, s)
    p, s = timed(lambda: HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Ftr, ytr).predict(Fte))
    record("Gradient boosting on 60 hand-crafted features", p, s)

    # ---- ablation: remove one feature group, re-run k-NN ----
    res["ablation_knn"] = {}
    start = 0
    for name, n in digits.FEATURE_GROUPS.items():
        keep = np.r_[0:start, start + n : digits.N_FEATURES]
        p = digits.KNN(7).fit(Ftr[:, keep], ytr).predict(Fte[:, keep])
        res["ablation_knn"][name] = round(100 * accuracy_score(yte, p), 2)
        print(f"  without {name:11s}: {res['ablation_knn'][name]:.2f}%")
        start += n

    best_name = max(res["models"], key=lambda m: res["models"][m]["accuracy"])
    best_pred = {"k-NN (k=7) on 60 hand-crafted features": knn_pred,
                 "SVM (RBF) on 60 hand-crafted features": svm_pred}.get(best_name, svm_pred)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ConfusionMatrixDisplay.from_predictions(yte, best_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix: SVM on hand-crafted features")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "digits_confusion.png", dpi=140)

    names = list(res["models"])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(names, [res["models"][n]["accuracy"] for n in names], color="#4C78A8")
    for i, n in enumerate(names):
        ax.text(res["models"][n]["accuracy"] + 0.2, i, f'{res["models"][n]["accuracy"]:.2f}%', va="center", fontsize=9)
    ax.set_xlim(max(0, min(res["models"][n]["accuracy"] for n in names) - 5), 101)
    ax.invert_yaxis(); ax.set_xlabel("MNIST test accuracy (%)")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "digits_models.png", dpi=140)

    (ROOT / "docs" / "results" / "digits.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

