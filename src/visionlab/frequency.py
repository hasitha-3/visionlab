"""Fourier transforms (from scratch) and frequency-domain restoration."""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
def dft_matrix(n: int) -> np.ndarray:
    k = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(k, k) / n)


def dft1(x: np.ndarray) -> np.ndarray:
    """O(N^2) discrete Fourier transform of a 1-D signal of any length."""
    x = np.asarray(x, dtype=complex)
    return dft_matrix(len(x)) @ x


def dft2(img: np.ndarray) -> np.ndarray:
    """O(M^2 N + M N^2) separable 2-D DFT of an arbitrary-size array."""
    f = np.asarray(img, dtype=complex)
    m, n = f.shape
    return dft_matrix(m) @ f @ dft_matrix(n).T


def _next_pow2(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


def fft1(x: np.ndarray) -> np.ndarray:
    """Radix-2 Cooley-Tukey FFT. Input is zero-padded to the next power of two,
    so the result equals ``numpy.fft.fft(x, n=next_pow2(len(x)))``.
    """
    x = np.asarray(x, dtype=complex)
    n = len(x)
    if n == 0:
        return x
    p = _next_pow2(n)
    if p != n:
        x = np.pad(x, (0, p - n))
    return _fft_pow2(x)


def _fft_pow2(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n == 1:
        return x
    even = _fft_pow2(x[0::2])
    odd = _fft_pow2(x[1::2])
    tw = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + tw, even - tw])


def _fft_axis0_pow2(x: np.ndarray) -> np.ndarray:
    """Iterative-recursive FFT along axis 0, vectorised across columns."""
    n = x.shape[0]
    if n == 1:
        return x
    even = _fft_axis0_pow2(x[0::2])
    odd = _fft_axis0_pow2(x[1::2])
    tw = np.exp(-2j * np.pi * np.arange(n // 2) / n)[:, None] * odd
    return np.concatenate([even + tw, even - tw], axis=0)


def fft2(img: np.ndarray) -> np.ndarray:
    """2-D FFT: 1-D FFT down every column, then along every row.
    Each axis is zero-padded to a power of two."""
    f = np.asarray(img, dtype=complex)
    m, n = f.shape
    f = np.pad(f, ((0, _next_pow2(m) - m), (0, _next_pow2(n) - n)))
    f = _fft_axis0_pow2(f)
    return _fft_axis0_pow2(f.T).T


def ifft2(spec: np.ndarray) -> np.ndarray:
    """Inverse 2-D FFT via the conjugation trick."""
    s = np.asarray(spec, dtype=complex)
    return np.conj(fft2(np.conj(s))) / s.size


def log_spectrum(spec: np.ndarray) -> np.ndarray:
    return np.log1p(np.abs(np.fft.fftshift(spec)))


# --------------------------------------------------------------------------- #
# Degradation models and metrics
# --------------------------------------------------------------------------- #
def motion_psf(length: int = 15, angle_deg: float = 0.0) -> np.ndarray:
    """Normalised linear motion-blur kernel of ``length`` pixels."""
    import cv2  # local import keeps the transforms above dependency-free

    psf = np.zeros((length, length), np.float32)
    psf[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    psf = cv2.warpAffine(psf, rot, (length, length))
    return psf / psf.sum()


def psf_to_otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Zero-pad ``psf`` to ``shape`` and centre it at the origin; return its FFT."""
    pad = np.zeros(shape, dtype=np.float64)
    ph, pw = psf.shape
    pad[:ph, :pw] = psf
    pad = np.roll(pad, (-(ph // 2), -(pw // 2)), axis=(0, 1))
    return np.fft.fft2(pad)


def blur(img: np.ndarray, psf: np.ndarray, noise_sigma: float = 0.0, seed: int = 0) -> np.ndarray:
    """Circularly blur ``img`` with ``psf`` and add Gaussian noise (float output)."""
    H = psf_to_otf(psf, img.shape)
    out = np.real(np.fft.ifft2(np.fft.fft2(img.astype(np.float64)) * H))
    if noise_sigma:
        out = out + np.random.default_rng(seed).normal(0, noise_sigma, out.shape)
    return out


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    e = rmse(a, b)
    return float("inf") if e == 0 else float(20 * np.log10(peak / e))


# --------------------------------------------------------------------------- #
# Restoration
# --------------------------------------------------------------------------- #
def wiener_deconvolve(degraded: np.ndarray, otf: np.ndarray, K: float = 0.01) -> np.ndarray:
    """Parametric Wiener filter  F = conj(H) / (|H|^2 + K) * G  (K ~ noise/signal power)."""
    G = np.fft.fft2(degraded.astype(np.float64))
    F = np.conj(otf) / (np.abs(otf) ** 2 + K) * G
    return np.clip(np.real(np.fft.ifft2(F)), 0, 255)


def select_k(degraded, otf, reference, candidates=(1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1)):
    """Pick the Wiener constant that minimises RMSE to a reference image.
    Returns ``(best_k, [(k, rmse, psnr), ...])``."""
    rows = []
    for k in candidates:
        r = wiener_deconvolve(degraded, otf, k)
        rows.append((k, rmse(r, reference), psnr(r, reference)))
    return min(rows, key=lambda t: t[1])[0], rows


def _radial(shape):
    h, w = shape
    y, x = np.ogrid[:h, :w]
    return np.hypot(x - w // 2, y - h // 2)


def butterworth_lowpass(img: np.ndarray, cutoff: float = 30, order: int = 2) -> np.ndarray:
    d = _radial(img.shape)
    mask = 1.0 / (1.0 + (d / cutoff) ** (2 * order))
    spec = np.fft.fftshift(np.fft.fft2(img.astype(np.float64))) * mask
    return np.clip(np.real(np.fft.ifft2(np.fft.ifftshift(spec))), 0, 255)


def notch_reject(img: np.ndarray, centers: list[tuple[int, int]], radius: float = 6) -> np.ndarray:
    """Zero out circular notches (given as offsets from the DC term, with their
    conjugate-symmetric partners) to remove periodic noise."""
    h, w = img.shape
    spec = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    y, x = np.ogrid[:h, :w]
    mask = np.ones((h, w))
    for (u, v) in centers:
        for sgn in (1, -1):
            mask[np.hypot(x - (w // 2 + sgn * u), y - (h // 2 + sgn * v)) <= radius] = 0
    return np.clip(np.real(np.fft.ifft2(np.fft.ifftshift(spec * mask))), 0, 255)


def find_spectral_peaks(img: np.ndarray, n: int = 1, guard: int = 8) -> list[tuple[int, int]]:
    """Locate the ``n`` strongest non-DC spectral peaks (offsets from DC) -
    handy for choosing notch centres automatically."""
    mag = np.abs(np.fft.fftshift(np.fft.fft2(img.astype(np.float64) - img.mean())))
    h, w = mag.shape
    mag[h // 2 - guard : h // 2 + guard + 1, w // 2 - guard : w // 2 + guard + 1] = 0
    mag[:, : w // 2] = 0  # keep one half; the conjugate partner is added by notch_reject
    peaks = []
    for _ in range(n):
        y, x = np.unravel_index(np.argmax(mag), mag.shape)
        peaks.append((int(x - w // 2), int(y - h // 2)))
        mag[max(0, y - guard) : y + guard + 1, max(0, x - guard) : x + guard + 1] = 0
    return peaks
