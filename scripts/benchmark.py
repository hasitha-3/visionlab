"""Speed of the vectorised implementations vs. the straightforward per-pixel loops
used in the original coursework. Writes docs/results/benchmark.json."""
import json
import time
from pathlib import Path

import numpy as np

from visionlab import detection as D, filters as F, frequency as Q

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)


# ---- reference loop implementations (as written in the assignments) ----
def median_loop(img, k):
    p = k // 2
    pad = np.pad(img.astype(np.float32), p, mode="reflect")
    out = np.zeros(img.shape, np.float32)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            out[y, x] = np.median(pad[y:y + k, x:x + k])
    return out


def bilateral_loop(img, k, sr, ss):
    p = k // 2
    f = img.astype(np.float32)
    pad = np.pad(f, p, mode="reflect")
    ax = np.arange(k) - p
    xx, yy = np.meshgrid(ax, ax)
    sp = np.exp(-(xx**2 + yy**2) / (2 * ss**2))
    out = np.zeros_like(f)
    for y in range(f.shape[0]):
        for x in range(f.shape[1]):
            patch = pad[y:y + k, x:x + k]
            w = sp * np.exp(-((patch - f[y, x]) ** 2) / (2 * sr**2))
            out[y, x] = (w * patch).sum() / w.sum()
    return out


def dft2_loop(f):
    M, N = f.shape
    F_ = np.zeros((M, N), complex)
    for u in range(M):
        for v in range(N):
            s = 0
            for m in range(M):
                for n in range(N):
                    s += f[m, n] * np.exp(-2j * np.pi * (u * m / M + v * n / N))
            F_[u, v] = s
    return F_


def harris_loop(gray, k=0.04, w=5):
    import cv2
    g = gray.astype(np.float32)
    ix, iy = cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1)
    ixx, iyy, ixy = ix * ix, iy * iy, ix * iy
    o = w // 2
    R = np.zeros(g.shape)
    for i in range(o, g.shape[0] - o):
        for j in range(o, g.shape[1] - o):
            a = ixx[i - o:i + o + 1, j - o:j + o + 1].sum()
            b = iyy[i - o:i + o + 1, j - o:j + o + 1].sum()
            c = ixy[i - o:i + o + 1, j - o:j + o + 1].sum()
            R[i, j] = a * b - c * c - k * (a + b) ** 2
    return R


def timeit(fn, repeat=3):
    best = 1e9
    for _ in range(repeat):
        t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
    return best


def row(name, slow, fast, note=""):
    r = {"task": name, "loop_s": round(slow, 4), "vectorised_s": round(fast, 4),
         "speedup": round(slow / fast, 1), "note": note}
    print(f"{name:34s} loop {slow:8.3f}s  vec {fast:8.4f}s  x{r['speedup']}")
    return r


def main():
    out = []
    img = rng.integers(0, 256, (200, 200)).astype(np.uint8)
    out.append(row("median 5x5 (200x200)", timeit(lambda: median_loop(img, 5), 1), timeit(lambda: F.median_filter(img, 5))))
    out.append(row("bilateral 7x7 (200x200)", timeit(lambda: bilateral_loop(img, 7, 75, 75), 1),
                   timeit(lambda: F.bilateral_filter(img, 7, 75, 75))))
    big = rng.integers(0, 256, (400, 400)).astype(np.uint8)
    out.append(row("harris response (400x400)", timeit(lambda: harris_loop(big), 1), timeit(lambda: D.harris_response(big))))
    small = rng.random((32, 32))
    out.append(row("2-D DFT 32x32 (4-loop vs matrix)", timeit(lambda: dft2_loop(small), 1), timeit(lambda: Q.dft2(small))))
    # asymptotics: 1-D DFT vs FFT
    sizes = [256, 512, 1024, 2048, 4096]
    asy = []
    for n in sizes:
        x = rng.normal(size=n)
        asy.append({"n": n, "dft_s": timeit(lambda: Q.dft1(x), 2), "fft_s": timeit(lambda: Q.fft1(x), 2),
                    "numpy_fft_s": timeit(lambda: np.fft.fft(x), 2)})
        print(asy[-1])
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results" / "benchmark.json").write_text(json.dumps({"speedups": out, "fft_scaling": asy}, indent=2))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.loglog(sizes, [a["dft_s"] for a in asy], "o-", label="O(N²) DFT")
    ax.loglog(sizes, [a["fft_s"] for a in asy], "s-", label="Cooley–Tukey FFT (ours)")
    ax.loglog(sizes, [a["numpy_fft_s"] for a in asy], "^-", label="numpy.fft")
    ax.set_xlabel("signal length N"); ax.set_ylabel("seconds"); ax.legend(); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(ROOT / "docs" / "figures" / "fft_scaling.png", dpi=140)


if __name__ == "__main__":
    main()
