"""Spatial-domain filters implemented from scratch with NumPy.

Every filter is fully vectorised with ``sliding_window_view`` and processed in
row blocks so memory stays bounded. Images are 2-D ``uint8``/float arrays.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_BLOCK_ELEMS = 8_000_000  # max elements materialised per block


def _check_odd(k: int) -> int:
    if k < 1 or k % 2 == 0:
        raise ValueError(f"kernel size must be a positive odd integer, got {k}")
    return k


def _windows(img: np.ndarray, kh: int, kw: int, mode: str = "reflect") -> np.ndarray:
    """Return a (H, W, kh, kw) strided view of the padded image."""
    padded = np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode=mode)
    return sliding_window_view(padded, (kh, kw))


def _blockwise(img: np.ndarray, kh: int, kw: int, fn, mode: str = "reflect", dtype=np.float32):
    """Apply ``fn(window_block) -> (rows, W)`` over row blocks of the window view."""
    win = _windows(img, kh, kw, mode)
    H, W = img.shape
    rows = max(1, _BLOCK_ELEMS // (W * kh * kw))
    out = np.empty((H, W), dtype=dtype)
    for r0 in range(0, H, rows):
        out[r0 : r0 + rows] = fn(win[r0 : r0 + rows])
    return out


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Linear filters
# --------------------------------------------------------------------------- #
def correlate2d(img: np.ndarray, kernel: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """2-D cross-correlation (what image-processing texts call "convolution").

    Output is float32 and has the same shape as the input.
    """
    k = np.asarray(kernel, dtype=np.float32)
    kh, kw = k.shape
    _check_odd(kh), _check_odd(kw)
    f = img.astype(np.float32)
    return _blockwise(f, kh, kw, lambda w: np.einsum("hwij,ij->hw", w, k), mode)


def gaussian_kernel(ksize: int, sigma: float) -> np.ndarray:
    ax = np.arange(ksize) - ksize // 2
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return (g / g.sum()).astype(np.float32)


def gaussian_filter(img: np.ndarray, ksize: int = 5, sigma: float = 1.5) -> np.ndarray:
    return to_uint8(correlate2d(img, gaussian_kernel(_check_odd(ksize), sigma)))


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = SOBEL_X.T.copy()
LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def sobel_magnitude(img: np.ndarray) -> np.ndarray:
    gx = correlate2d(img, SOBEL_X)
    gy = correlate2d(img, SOBEL_Y)
    return np.hypot(gx, gy)


def laplacian(img: np.ndarray) -> np.ndarray:
    return correlate2d(img, LAPLACIAN_4)


def laplacian_sharpen(img: np.ndarray, c: float) -> np.ndarray:
    """g = f - c * lap(f)."""
    return to_uint8(img.astype(np.float32) - c * laplacian(img))


def unsharp_mask(img: np.ndarray, k: float) -> np.ndarray:
    """g = f + k (f - f_blur) with the 4-neighbour mean as the blur.

    The 4-neighbour mean is ``f + lap(f)/4``, hence ``f - f_blur = -lap(f)/4``
    and USM reduces *exactly* to Laplacian sharpening with ``c = k/4``.
    """
    f = img.astype(np.float32)
    blur = f + laplacian(f) / 4.0
    return to_uint8(f + k * (f - blur))


# --------------------------------------------------------------------------- #
# Rank (order-statistic) filters
# --------------------------------------------------------------------------- #
def _rank(img: np.ndarray, ksize: int, reducer) -> np.ndarray:
    _check_odd(ksize)
    out = _blockwise(
        img.astype(np.float32), ksize, ksize, lambda w: reducer(w, axis=(-2, -1))
    )
    return to_uint8(out)


def max_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    return _rank(img, ksize, np.max)


def min_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    return _rank(img, ksize, np.min)


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    return _rank(img, ksize, np.median)


def adaptive_median_filter(img: np.ndarray, max_ksize: int = 7) -> np.ndarray:
    """Adaptive median filter (Gonzalez & Woods, stages A and B).

    The window grows from 3x3 up to ``max_ksize`` until the median is not an
    impulse; only pixels that are themselves impulses are replaced; if no window size\n    yields a usable median the pixel is left unchanged.
    """
    _check_odd(max_ksize)
    f = img.astype(np.float32)
    out = f.copy()
    undecided = np.ones(f.shape, dtype=bool)
    k = 3
    while True:
        zmin = _blockwise(f, k, k, lambda w: w.min(axis=(-2, -1)))
        zmax = _blockwise(f, k, k, lambda w: w.max(axis=(-2, -1)))
        zmed = _blockwise(f, k, k, lambda w: np.median(w, axis=(-2, -1)))
        level_a = (zmed > zmin) & (zmed < zmax)  # median is not an impulse
        pixel_ok = (f > zmin) & (f < zmax)  # stage B: pixel is not an impulse
        decide = undecided & level_a
        out[decide] = np.where(pixel_ok, f, zmed)[decide]
        undecided &= ~level_a
        if k >= max_ksize or not undecided.any():
            break
        k += 2
    # reached the max window without a non-impulse median: keep the pixel (Gonzalez & Woods)
    return to_uint8(out)


# --------------------------------------------------------------------------- #
# Bilateral filter
# --------------------------------------------------------------------------- #
def bilateral_filter(
    img: np.ndarray, ksize: int = 5, sigma_range: float = 75, sigma_space: float = 75
) -> np.ndarray:
    """Edge-preserving smoothing: spatial Gaussian x range (intensity) Gaussian."""
    _check_odd(ksize)
    ax = np.arange(ksize) - ksize // 2
    xx, yy = np.meshgrid(ax, ax)
    spatial = np.exp(-(xx**2 + yy**2) / (2.0 * sigma_space**2)).astype(np.float32)
    f = img.astype(np.float32)

    def run(win):
        centre = win[..., ksize // 2, ksize // 2][..., None, None]
        w = spatial * np.exp(-((win - centre) ** 2) / (2.0 * sigma_range**2))
        return (w * win).sum(axis=(-2, -1)) / w.sum(axis=(-2, -1))

    return to_uint8(_blockwise(f, ksize, ksize, run))

