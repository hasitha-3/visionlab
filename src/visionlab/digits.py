"""Hand-crafted-feature digit recognition (classical CV features -> ML classifiers)."""
from __future__ import annotations

import cv2
import numpy as np

_K2 = np.ones((2, 2), np.uint8)
FEATURE_GROUPS = {
    "fft_radial": 8, "morphology": 10, "hu_moments": 7, "projection": 6,
    "zoning": 16, "regional": 11, "symmetry": 2,
}
N_FEATURES = sum(FEATURE_GROUPS.values())  # 60


def binarise(img: np.ndarray) -> np.ndarray:
    _, b = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(b, cv2.MORPH_OPEN, _K2)


def fft_radial(img: np.ndarray, bins: int = 8) -> np.ndarray:
    mag = np.abs(np.fft.fftshift(np.fft.fft2(img)))
    h, w = img.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.hypot(x - cx, y - cy).astype(int)
    max_r = min(cy, cx)
    out = np.zeros(bins)
    for i in range(bins):
        m = (r >= i * max_r // bins) & (r < (i + 1) * max_r // bins)
        out[i] = np.log1p(mag[m].mean()) if m.any() else 0.0
    return out


def morphology(b: np.ndarray) -> np.ndarray:
    # holes = background components (4-connected, on a padded canvas) minus the outer background
    bg = cv2.connectedComponents(cv2.bitwise_not(np.pad(b, 1)), connectivity=4)[0] - 1
    holes = max(bg - 1, 0)
    comps = cv2.connectedComponents(b)[0] - 1
    f = [holes, comps - holes, comps]
    ext, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not ext:
        return np.array(f + [0, 0, 0, 0, 1.0, 0, 0], float)
    c = max(ext, key=cv2.contourArea)
    area, per = cv2.contourArea(c), cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    hull = cv2.contourArea(cv2.convexHull(c))
    f += [area, per, per / (area + 1e-10), 4 * np.pi * area / (per**2 + 1e-10),
          h / w if w else 1.0, area / (w * h) if w * h else 0.0, area / (hull + 1e-10)]
    return np.array(f, float)


def hu(b: np.ndarray) -> np.ndarray:
    ext, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not ext:
        return np.zeros(7)
    v = cv2.HuMoments(cv2.moments(max(ext, key=cv2.contourArea))).ravel()
    return -np.sign(v) * np.log10(np.abs(v) + 1e-10)


def projection(b: np.ndarray) -> np.ndarray:
    h, w = b.shape
    hp, vp = b.sum(1) / 255.0, b.sum(0) / 255.0
    return np.array([hp.max(), hp.argmax() / h, hp.std(), vp.max(), vp.argmax() / w, vp.std()])


def zoning(b: np.ndarray, n: int = 4) -> np.ndarray:
    h, w = b.shape
    return np.array([(b[i*h//n:(i+1)*h//n, j*w//n:(j+1)*w//n] > 0).mean()
                     for i in range(n) for j in range(n)])


def regional(b: np.ndarray) -> np.ndarray:
    h, w = b.shape
    on = b > 0
    tot = b.sum() + 1e-10
    t = h // 3
    return np.array([
        on[:t].mean(), on[t:2*t].mean(), on[2*t:].mean(),
        on[:, : w // 2].mean(), on[:, w // 2:].mean(),
        on[:t, 2*w//3:].mean(), on[2*h//3:, : w//3].mean(),
        b[: h//2, : w//2].sum() / tot, b[: h//2, w//2:].sum() / tot,
        b[h//2:, : w//2].sum() / tot, b[h//2:, w//2:].sum() / tot])


def symmetry(b: np.ndarray) -> np.ndarray:
    on = b > 0
    h, w = on.shape
    l, r = on[:, : w // 2], np.fliplr(on[:, w // 2:])
    t, bt = on[: h // 2], np.flipud(on[h // 2:])
    iou = lambda a, c: (a & c).sum() / ((a | c).sum() + 1e-10)
    return np.array([iou(l, r), iou(t, bt)])


def extract_features(img: np.ndarray) -> np.ndarray:
    """60-D descriptor of a 28x28 uint8 digit."""
    b = binarise(img)
    return np.concatenate([fft_radial(img), morphology(b), hu(b), projection(b),
                           zoning(b), regional(b), symmetry(b)])


def extract_batch(images: np.ndarray) -> np.ndarray:
    return np.stack([extract_features(i) for i in images])


class KNN:
    """Distance-weighted k-NN with z-score normalisation, vectorised in batches."""

    def __init__(self, k: int = 7):
        self.k = k

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-10
        self.X = ((X - self.mu) / self.sd).astype(np.float32)
        self.y = np.asarray(y)
        self.classes = np.unique(self.y)
        return self

    def predict(self, X, batch: int = 1024):
        Z = ((X - self.mu) / self.sd).astype(np.float32)
        train_sq = (self.X**2).sum(1)
        out = []
        for i in range(0, len(Z), batch):
            q = Z[i:i + batch]
            d2 = (q**2).sum(1)[:, None] - 2 * q @ self.X.T + train_sq[None]
            idx = np.argpartition(d2, self.k, axis=1)[:, : self.k]
            d = np.sqrt(np.maximum(np.take_along_axis(d2, idx, 1), 0))
            w = 1.0 / (d + 1e-10)
            votes = np.zeros((len(q), len(self.classes)))
            for ci, c in enumerate(self.classes):
                votes[:, ci] = (w * (self.y[idx] == c)).sum(1)
            out.append(self.classes[votes.argmax(1)])
        return np.concatenate(out)

