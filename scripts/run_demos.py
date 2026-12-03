"""Generate every figure/number used in the README from the sample images in data/."""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visionlab import detection as D, filters as F, frequency as Q, omr

ROOT = Path(__file__).resolve().parents[1]
IMG, FIG = ROOT / "data" / "images", ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
stats: dict = {}


def gray(name):
    return cv2.imread(str(IMG / name), cv2.IMREAD_GRAYSCALE)


def show(ax, im, title, cmap="gray"):
    ax.imshow(im, cmap=cmap)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)


# 1 ---------------------------------------------------------------- denoising
def denoise():
    ims = {"sp1": gray("noisy_sp_1.png"), "sp2": gray("noisy_sp_2.png")}
    fig, ax = plt.subplots(2, 4, figsize=(14, 7))
    for r, (k, im) in enumerate(ims.items()):
        show(ax[r, 0], im, f"{k}: noisy input")
        show(ax[r, 1], F.median_filter(im, 3), "median 3x3")
        show(ax[r, 2], F.median_filter(im, 7), "median 7x7")
        show(ax[r, 3], F.adaptive_median_filter(im, 7), "adaptive median (max 7)")
    save(fig, "denoise.png")

    # quantitative: synthetic salt & pepper on a clean image
    clean = gray("edges.jpg")
    rng = np.random.default_rng(1)
    rows = {}
    for p in (0.1, 0.3, 0.5):
        m = rng.random(clean.shape)
        noisy = clean.copy(); noisy[m < p / 2] = 0; noisy[m > 1 - p / 2] = 255
        rows[str(p)] = {"noisy": round(Q.psnr(noisy, clean), 2),
                        "median3": round(Q.psnr(F.median_filter(noisy, 3), clean), 2),
                        "median7": round(Q.psnr(F.median_filter(noisy, 7), clean), 2),
                        "adaptive7": round(Q.psnr(F.adaptive_median_filter(noisy, 7), clean), 2)}
    stats["salt_pepper_psnr_db"] = rows


# 2 ------------------------------------------------- bilateral vs gaussian
def bilateral():
    im = gray("edges.jpg")
    g = F.gaussian_filter(im, 5, 1.5)
    b = F.bilateral_filter(im, 5, 75, 75)
    fig, ax = plt.subplots(2, 3, figsize=(14, 6.5))
    for i, (t, x) in enumerate([("original", im), ("Gaussian (σ=1.5)", g), ("bilateral (σr=σs=75)", b)]):
        show(ax[0, i], x, t)
        show(ax[1, i], np.clip(F.sobel_magnitude(x), 0, 255), f"Sobel of {t}")
    save(fig, "bilateral_vs_gaussian.png")


# 3 ------------------------------------------------------------ restoration
def restoration():
    clean = gray("edges.jpg").astype(np.float64)
    psf = Q.motion_psf(21, 0)
    degraded = Q.blur(clean, psf, noise_sigma=2.0)
    otf = Q.psf_to_otf(psf, clean.shape)
    k, table = Q.select_k(degraded, otf, clean)
    restored = Q.wiener_deconvolve(degraded, otf, k)
    stats["wiener"] = {"best_K": k, "psnr_degraded": round(Q.psnr(degraded, clean), 2),
                       "psnr_restored": round(Q.psnr(restored, clean), 2),
                       "sweep": [{"K": a, "rmse": round(b, 2), "psnr": round(c, 2)} for a, b, c in table]}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    show(ax[0], clean, "original")
    show(ax[1], np.clip(degraded, 0, 255), f"motion blur (21 px) + noise  PSNR {stats['wiener']['psnr_degraded']} dB")
    show(ax[2], restored, f"Wiener, K={k:g}  PSNR {stats['wiener']['psnr_restored']} dB")
    save(fig, "wiener.png")

    # periodic-noise removal with automatic notch detection
    h, w = clean.shape
    y, x = np.mgrid[:h, :w]
    noisy = clean + 45 * np.sin(2 * np.pi * (60 * x / w + 40 * y / h))
    peaks = Q.find_spectral_peaks(noisy, n=1, guard=10)
    cleaned = Q.notch_reject(noisy, peaks, radius=4)
    stats["notch"] = {"peak_found": peaks, "psnr_noisy": round(Q.psnr(np.clip(noisy, 0, 255), clean), 2),
                      "psnr_cleaned": round(Q.psnr(cleaned, clean), 2)}
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    show(ax[0], np.clip(noisy, 0, 255), f"sinusoidal noise  {stats['notch']['psnr_noisy']} dB")
    show(ax[1], Q.log_spectrum(Q.fft2(noisy)), "spectrum (note the spike pair)")
    ax[1].set_xlim(0, 1024); ax[1].set_ylim(1024, 0)
    show(ax[2], cleaned, f"notch-filtered  {stats['notch']['psnr_cleaned']} dB")
    show(ax[3], clean, "original")
    save(fig, "notch.png")


# 4 ------------------------------------------------------------------ Fourier
def fourier():
    t = np.linspace(0, 2 * np.pi, 128)
    X, Y = np.meshgrid(t, t)
    sigs = {"sin(x)": 0.5 * (1 + np.sin(X)), "sin(xy)": 0.5 * (1 + np.sin(X * Y)),
            "sin(x²+y²)": 0.5 * (1 + np.sin(X**2 + Y**2))}
    fig, ax = plt.subplots(2, 3, figsize=(11, 7))
    for i, (n, s) in enumerate(sigs.items()):
        show(ax[0, i], s, n)
        spec = Q.fft2(s)
        assert np.allclose(spec, np.fft.fft2(s))
        show(ax[1, i], Q.log_spectrum(spec), f"log|FFT| (ours = numpy)")
    save(fig, "fourier.png")


# 5 ----------------------------------------------------------- circles / Harris
def circles_and_corners():
    img = cv2.imread(str(IMG / "hough.jpg"))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.bilateralFilter(cv2.equalizeHist(g), 11, 75, 75)
    edges = cv2.morphologyEx(cv2.Canny(g, 40, 100), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    found = D.hough_circles(edges, 55, 75, 1, vote_frac=1.8, min_dist=100)
    res = img.copy()
    for x, y, r, _ in found:
        cv2.circle(res, (x, y), r, (0, 255, 0), 3)
        cv2.circle(res, (x, y), 3, (0, 0, 255), -1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    show(ax[0], cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "input")
    show(ax[1], edges, "Canny + closing")
    show(ax[2], cv2.cvtColor(res, cv2.COLOR_BGR2RGB), f"our Hough: {len(found)} circles")
    save(fig, "hough_circles.png")
    stats["hough_circles_image"] = {"detected": len(found)}

    coin = cv2.imread(str(IMG / "coin.jpg"))
    s = 0.25
    small = cv2.resize(coin, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cg = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, th = cv2.threshold(cg, 90, 255, cv2.THRESH_BINARY_INV)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=3)
    ce = cv2.Canny(th, 50, 150)
    ours = D.hough_circles(ce, 55, 95, 2, vote_frac=1.2, min_dist=80)
    ref = cv2.HoughCircles(cv2.GaussianBlur(th, (9, 9), 2), cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                           param1=100, param2=40, minRadius=55, maxRadius=95)
    n_ref = 0 if ref is None else ref.shape[1]
    res = small.copy()
    for x, y, r, _ in ours:
        cv2.circle(res, (x, y), r, (0, 255, 0), 2)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    show(ax[0], cv2.cvtColor(small, cv2.COLOR_BGR2RGB), "coins")
    show(ax[1], th, "threshold + morphology")
    show(ax[2], cv2.cvtColor(res, cv2.COLOR_BGR2RGB), f"our Hough: {len(ours)} coins (OpenCV: {n_ref})")
    save(fig, "coins.png")
    stats["coins"] = {"ours": len(ours), "opencv": n_ref}

    img = cv2.imread(str(IMG / "harris.jpg"))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, R = D.harris_corners(g, rel_thresh=0.01, nms=9)
    ref = cv2.cornerHarris(np.float32(g), 5, 3, 0.04)
    ref_n = int(((ref == cv2.dilate(ref, np.ones((9, 9)))) & (ref > 0.01 * ref.max())).sum())
    res = img.copy()
    for x, y, _ in corners:
        cv2.circle(res, (x, y), 7, (0, 255, 0), 2)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    show(ax[0], cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "input")
    show(ax[1], np.log1p(np.maximum(R, 0)), "Harris response (log)", "hot")
    show(ax[2], cv2.cvtColor(res, cv2.COLOR_BGR2RGB), f"{len(corners)} corners (cv2.cornerHarris: {ref_n})")
    save(fig, "harris.png")
    stats["harris"] = {"ours": len(corners), "opencv_cornerHarris": ref_n}


# 6 ---------------------------------------------------- thresholding & skeleton
def morphology():
    im = gray("thresholding.png")
    otsu, t = D.otsu_threshold(im)
    t_cv, _ = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    show(ax[0], im, "input")
    show(ax[1], D.binary_threshold(im, 135), "global T=135")
    show(ax[2], D.adaptive_mean_threshold(im, 15, 5), "adaptive mean")
    show(ax[3], otsu, f"Otsu (ours t={t}, OpenCV t={int(t_cv)})")
    save(fig, "thresholding.png")
    stats["otsu"] = {"ours": t, "opencv": int(t_cv)}

    fp = gray("fingerprint.png")
    clean = cv2.medianBlur(fp, 11)
    _, bw = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    skel = D.zhang_suen_thinning(bw)
    mins = D.find_minutiae(skel)
    vis = cv2.cvtColor(skel, cv2.COLOR_GRAY2BGR)
    for kind, x, y in mins:
        cv2.circle(vis, (x, y), 5, (0, 0, 255) if kind == "termination" else (0, 200, 0), -1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    show(ax[0], fp, "fingerprint"); show(ax[1], skel, "Zhang–Suen skeleton (ours)")
    show(ax[2], cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
         f"minutiae: {sum(k=='termination' for k,_,_ in mins)} endings (red), {sum(k=='bifurcation' for k,_,_ in mins)} bifurcations (green)")
    save(fig, "fingerprint.png")
    stats["fingerprint_minutiae"] = len(mins)

    human = cv2.imread(str(IMG / "human.png"), cv2.IMREAD_UNCHANGED)[:, :, 3]
    sk = D.zhang_suen_thinning(human)
    ref = cv2.ximgproc.thinning(human, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    near = lambda a: cv2.dilate((a > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # 1-px tolerance
    inter = ((sk > 0) & near(ref)).sum(); union = (sk > 0).sum()  # share of our skeleton within 1 px of OpenCV
    fig, ax = plt.subplots(1, 2, figsize=(8, 4.4))
    show(ax[0], human, "silhouette"); show(ax[1], sk, f"skeleton ({inter/union:.0%} within 1 px of OpenCV thinning)")
    save(fig, "skeleton.png")
    stats["skeleton_within_1px_of_opencv"] = round(float(inter / union), 3)


# 7 --------------------------------------------------------------------- OMR
def run_omr():
    res = omr.evaluate_sheet(str(ROOT / "data/omr/sheet.jpeg"), str(ROOT / "data/omr/answer_key.json"))
    stats["omr"] = {"roll_number": res.roll_number, "bubbles_found": res.n_bubbles,
                    "fill_threshold_otsu": round(res.threshold, 3), "questions_read": len(res.answers), **(res.score or {})}
    print(stats["omr"])


if __name__ == "__main__":
    for fn in (denoise, bilateral, restoration, fourier, circles_and_corners, morphology, run_omr):
        print("->", fn.__name__)
        fn()
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results" / "demos.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))
