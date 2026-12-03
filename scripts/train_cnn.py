"""Train a small CNN on MNIST and add it to the model comparison.

Requires data/mnist_cache.npz (created by scripts/train_digits.py) and PyTorch.
Usage:  python scripts/train_cnn.py [--epochs 5] [--limit N]
Writes docs/results/cnn.json and docs/figures/cnn_*.png
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from visionlab import cnn

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    z = np.load(ROOT / "data" / "mnist_cache.npz")
    X, y = z["X"].reshape(-1, 28, 28), z["y"]
    Xtr, ytr, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]
    if a.limit:
        Xtr, ytr = Xtr[: a.limit], ytr[: a.limit]

    model = cnn.DigitCNN()
    print(f"parameters: {cnn.n_params(model):,}")
    accs = []

    def log(ep, loss):
        acc = 100 * (cnn.predict(model, Xte) == yte).mean()
        accs.append(float(acc))
        print(f"epoch {ep}: train loss {loss:.4f}  test acc {acc:.2f}%", flush=True)

    t = time.perf_counter()
    hist = cnn.fit(model, Xtr, ytr, epochs=a.epochs, on_epoch=log)
    secs = time.perf_counter() - t
    pred = cnn.predict(model, Xte)
    acc = 100 * float((pred == yte).mean())
    print(f"final test accuracy {acc:.2f}% in {secs:.0f}s")

    res = {"epochs": a.epochs, "parameters": cnn.n_params(model), "test_accuracy": round(acc, 2),
           "train_seconds_cpu": round(secs), "train_loss": [round(h, 4) for h in hist],
           "test_acc_per_epoch": [round(x, 2) for x in accs], "n_train": len(Xtr),
           "errors": int((pred != yte).sum())}
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results" / "cnn.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(range(1, len(hist) + 1), hist, "o-"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("train loss")
    ax[1].plot(range(1, len(accs) + 1), accs, "s-", color="C1"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("test accuracy (%)")
    for x in ax: x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(ROOT / "docs" / "figures" / "cnn_training.png", dpi=140)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"CNN confusion matrix ({acc:.2f}%)")
    fig.tight_layout(); fig.savefig(ROOT / "docs" / "figures" / "cnn_confusion.png", dpi=140)


if __name__ == "__main__":
    main()
