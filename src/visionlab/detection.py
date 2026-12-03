"""Thresholding, Hough circles, Harris corners, thinning and minutiae - from scratch."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


# --------------------------------------------------------------------------- #
# Thresholding
# --------------------------------------------------------------------------- #
def binary_threshold(img: np.ndarray, t: float) -> np.ndarray:
    return ((img > t) * 255).astype(np.uint8)


def otsu_threshold(img: np.ndarray) -> tuple[np.ndarray, int]:
    """Otsu's method via cumulative histogram sums (vectorised). Returns (binary, t)."""
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256)
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * levels)
    with np.errstate(divide="ignore", invalid="ignore"):
        m0 = s0 / w0
        m1 = (s0[-1] - s0) / w1
        between = w0 * w1 * (m0 - m1) ** 2
    t = int(np.nanargmax(np.where((w0 > 0) & (w1 > 0), between, -1)))
    return binary_threshold(img, t), t


def adaptive_mean_threshold(img: np.ndarray, block_size: int = 15, c: float = 5) -> np.ndarray:
    """Pixel is foreground if it exceeds (local mean - c). O(HW) via a box filter."""
    mean = cv2.boxFilter(img.astype(np.float32), -1, (block_size, block_size),
                         borderType=cv2.BORDER_REPLICATE)
    return ((img > mean - c) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Hough circle transform
# --------------------------------------------------------------------------- #
def hough_circles(edges: np.ndarray, r_min: int, r_max: int, r_step: int = 1,
                  vote_frac: float = 1.5, min_dist: int = 10, n_angles: int = 360):
    """Circle Hough transform on a binary edge map.

    Each edge pixel votes for all centres at distance ``r``; the accumulator is
    normalised by the circle circumference so ``vote_frac`` is "the fraction of
    the perimeter that must be supported by edges". Greedy non-maximum
    suppression removes duplicate centres closer than ``min_dist``.

    Returns a list of ``(cx, cy, r, score)`` sorted by score.
    """
    H, W = edges.shape
    ys, xs = np.nonzero(edges)
    theta = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    radii = np.arange(r_min, r_max + 1, r_step)
    acc = np.zeros((len(radii), H, W), dtype=np.float32)
    for i, r in enumerate(radii):
        cx = np.rint(xs[:, None] - r * cos_t[None]).astype(np.int32).ravel()
        cy = np.rint(ys[:, None] - r * sin_t[None]).astype(np.int32).ravel()
        ok = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        flat = np.bincount(cy[ok] * W + cx[ok], minlength=H * W)
        acc[i] = flat.reshape(H, W)
        acc[i] = cv2.blur(acc[i], (3, 3)) * 9 / n_angles  # sum over 3x3: tolerate rounding
    local_max = acc == ndi.maximum_filter(acc, size=(3, 5, 5))
    ri, cy_, cx_ = np.nonzero(local_max & (acc >= vote_frac))
    cand = sorted(zip(acc[ri, cy_, cx_], cx_, cy_, radii[ri]), reverse=True)
    kept: list[tuple[int, int, int, float]] = []
    for score, x, y, r in cand:
        if all(np.hypot(x - kx, y - ky) >= min_dist for kx, ky, _, _ in kept):
            kept.append((int(x), int(y), int(r), float(score)))
    return kept


# --------------------------------------------------------------------------- #
# Harris corners
# --------------------------------------------------------------------------- #
def harris_response(gray: np.ndarray, k: float = 0.04, window: int = 5) -> np.ndarray:
    g = gray.astype(np.float32)
    ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    box = lambda a: cv2.boxFilter(a, -1, (window, window), normalize=False)
    sxx, syy, sxy = box(ix * ix), box(iy * iy), box(ix * iy)
    return (sxx * syy - sxy**2) - k * (sxx + syy) ** 2


def harris_corners(gray: np.ndarray, k: float = 0.04, window: int = 5,
                   rel_thresh: float = 0.01, nms: int = 5):
    """Return ``(corners[(x, y, R)], response)`` after thresholding and NMS."""
    R = harris_response(gray, k, window)
    peaks = (R == ndi.maximum_filter(R, size=nms)) & (R > rel_thresh * R.max())
    ys, xs = np.nonzero(peaks)
    return [(int(x), int(y), float(R[y, x])) for y, x in zip(ys, xs)], R


# --------------------------------------------------------------------------- #
# Zhang-Suen thinning and minutiae (crossing number)
# --------------------------------------------------------------------------- #
def _neighbours(b: np.ndarray):
    """P2..P9 in clockwise order starting north, for a 0/1 uint8 image."""
    p = np.pad(b, 1)
    return [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:],
            p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]


def zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    """Vectorised Zhang-Suen thinning. Input/Output: uint8 image, foreground > 0."""
    b = (binary > 0).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            n = _neighbours(b)
            p2, p3, p4, p5, p6, p7, p8, p9 = n
            B = sum(x.astype(np.int16) for x in n)
            seq = n + [n[0]]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int16) for i in range(8))
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            kill = (b == 1) & (B >= 2) & (B <= 6) & (A == 1) & cond
            if kill.any():
                b[kill] = 0
                changed = True
        if not changed:
            return b * 255


def crossing_number(skel: np.ndarray) -> np.ndarray:
    n = _neighbours((skel > 0).astype(np.uint8))
    seq = n + [n[0]]
    return sum(np.abs(seq[i].astype(np.int16) - seq[i + 1].astype(np.int16)) for i in range(8)) // 2


def find_minutiae(skel: np.ndarray, border: int = 5, min_dist: int = 10):
    """Ridge endings (CN=1) and bifurcations (CN=3) on a 1-px skeleton.
    Returns a list of ``(kind, x, y)`` after greedy de-duplication."""
    cn = crossing_number(skel)
    on = skel > 0
    mask = np.zeros_like(on)
    mask[border:-border, border:-border] = True
    pts = [("termination", x, y) for y, x in zip(*np.nonzero(on & mask & (cn == 1)))]
    pts += [("bifurcation", x, y) for y, x in zip(*np.nonzero(on & mask & (cn == 3)))]
    kept: list = []
    for kind, x, y in pts:
        if all(np.hypot(x - kx, y - ky) >= min_dist for _, kx, ky in kept):
            kept.append((kind, int(x), int(y)))
    return kept


