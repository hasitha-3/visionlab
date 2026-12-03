# visionlab — classical computer vision from scratch, plus an ML digit pipeline

[![tests](https://github.com/hasitha-3/visionlab/actions/workflows/ci.yml/badge.svg)](https://github.com/hasitha-3/visionlab/actions)

A small, tested Python library that re-implements the core algorithms of a Digital Image Processing
course in **NumPy** (no OpenCV calls inside the algorithms under test), then uses them end to end:
denoising, frequency-domain restoration, circle/corner detection, fingerprint minutiae, optical mark
recognition (OMR), and a hand-crafted-feature **MNIST classifier** benchmarked against SVM and gradient boosting.

Built by consolidating three DIP assignments (A2 filtering & Fourier, A3 restoration & classification,
A4 detection & morphology) into one package — rewritten as vectorised, unit-tested code, with
bugs from the original notebooks found and fixed (see [Fixes](#what-i-fixed-while-consolidating)).

| Module | What is implemented from scratch |
|---|---|
| `filters` | 2-D correlation, Gaussian, Sobel, Laplacian, unsharp mask, min/max/median, **adaptive median**, **bilateral** |
| `frequency` | DFT (1-D/2-D), **radix-2 Cooley–Tukey FFT** (1-D/2-D/inverse), motion-blur PSF/OTF, **Wiener deconvolution** with K-selection, Butterworth low-pass, automatic **notch filter** |
| `detection` | Otsu / adaptive thresholding, **Hough circle transform**, **Harris corners**, **Zhang–Suen thinning**, minutiae via crossing number |
| `digits` | 60-D feature descriptor (radial FFT, topology/holes, Hu moments, projections, zoning, symmetry) + vectorised **k-NN** |
| `cnn` | PyTorch **CNN** baseline (optional dependency) for the same MNIST benchmark |
| `omr` | Bubble detection → grid clustering → answer/roll-number extraction → scoring |

## Results (all reproducible with the scripts below)

### MNIST digit recognition (60k train / 10k test)

| Model | Test accuracy |
|---|---|
| k-NN on raw pixels (baseline) | 94.43 % |
| k-NN on 60 hand-crafted features (original A3 approach) | 88.70 % |
| Gradient boosting on the same 60 features | 94.02 % |
| SVM (RBF) on the same 60 features | 94.86 % |
| **Small CNN (PyTorch, 422 k params, 6 epochs, CPU)** | **99.41 %** |

The CNN (`visionlab.cnn`: two conv-BN-ReLU-pool blocks + 2 FC layers, AdamW + one-cycle LR, ±2 px shift augmentation)
trains in ~6 minutes on a laptop CPU and makes 59 errors on the 10k test set. It was trained once with a fixed seed and the
final-epoch model is reported (no checkpoint selection on the test set). Learned features beat the best hand-crafted
pipeline by 4.5 points — the hand-crafted route is cheaper per image to explain, not more accurate.

* Feature extraction runs at **2.2 ms / image**. A 60-number descriptor matches raw 784-pixel k-NN accuracy with an SVM, i.e. the engineered features carry the discriminative information in 13× fewer dimensions.
* Ablation (drop one feature group, re-run k-NN): zoning (−2.7 pts) and radial-FFT (−1.9 pts) matter most; removing Hu moments *improves* k-NN slightly (+1.1), a reminder that unweighted distance metrics suffer from noisy dimensions — which the SVM handles better.

![models](docs/figures/digits_models.png)
![confusion](docs/figures/digits_confusion.png)
![cnn](docs/figures/cnn_training.png)

### Speed: vectorised vs. the per-pixel loops in the original assignments

| Task | Loop version | Vectorised | Speed-up |
|---|---|---|---|
| Median 5×5, 200×200 | 1.34 s | 0.029 s | **46×** |
| Bilateral 7×7, 200×200 | 0.86 s | 0.045 s | **19×** |
| Harris response, 400×400 | 2.16 s | 0.006 s | **382×** |

The from-scratch FFT matches `numpy.fft` to machine precision and beats the O(N²) DFT **~24× at N = 4096**
(`docs/figures/fft_scaling.png`).

### Image processing demos

**Impulse-noise removal** — PSNR (dB) on a synthetic salt-and-pepper test:

| Noise density | Noisy | Median 3×3 | Median 7×7 | **Adaptive median** |
|---|---|---|---|---|
| 10 % | 15.2 | 29.2 | 25.2 | **32.8** |
| 30 % | 10.4 | 22.8 | 25.0 | **30.3** |
| 50 % | 8.2 | 15.0 | 24.3 | **27.4** |

![denoise](docs/figures/denoise.png)

**Restoration** — 21-px motion blur + noise → Wiener filter with the constant K chosen by sweeping against a reference
(23.0 → **25.9 dB**), and periodic-noise removal where the notch is located automatically from the spectrum peak (18.3 → **49.9 dB**).

![wiener](docs/figures/wiener.png)
![notch](docs/figures/notch.png)

**Edge-preserving smoothing** — bilateral vs Gaussian before Sobel: `docs/figures/bilateral_vs_gaussian.png`.

**Detection**

| | Result |
|---|---|
| Coin counting (Hough circles) | 5 / 5 coins found, same as `cv2.HoughCircles` |
| Harris corners | 149 corners — identical count to `cv2.cornerHarris` + NMS |
| Otsu threshold | t = 153, identical to OpenCV |
| Zhang–Suen skeleton | 92 % of pixels within 1 px of OpenCV's thinning |

![coins](docs/figures/coins.png)
![harris](docs/figures/harris.png)
![fingerprint](docs/figures/fingerprint.png)

**OMR** — on the sample 150-question sheet the pipeline reads the roll number (`87000757`) and scores
**145 correct / 4 incorrect / 1 unattempted = 575.5 marks**. The fill threshold is chosen *without* the answer key
(Otsu on the fill-ratio histogram); the original notebook tuned it against the key.

## What I fixed while consolidating

* **Laplacian sharpening = unsharp masking, correctly.** The A2 write-up used `f_blur = (f + ∇²f)/4`, which made the algebra require `k = 0`.
  The 4-neighbour mean is actually `f + ∇²f/4`, which gives *exactly* `c = k/4` (verified by a unit test).
* **"Holes" feature was wrong.** The A3 code counted contours with a parent in an *inverted* image, which counts digit components, not holes.
  Holes are now counted as enclosed 4-connected background components (an "8" → 2, tested).
* **Zero-padded bilateral borders** darkened image edges; now uses reflect padding.
* **Label leakage in OMR:** the decision threshold was grid-searched against the answer key. Now unsupervised.
* **Hough accumulator** normalised so the vote threshold means "fraction of the perimeter covered by edges" regardless of radius.
* Adaptive median follows the Gonzalez–Woods algorithm (leave a pixel untouched if no window gives a valid median).

## Install & run

```bash
pip install -e ".[dev]"
pytest -q                               # 33 tests (CNN test skipped if PyTorch is absent): each algorithm is checked against NumPy/OpenCV/sklearn or a known answer
python scripts/run_demos.py             # regenerates docs/figures/* and docs/results/demos.json
python scripts/benchmark.py             # speed-ups + FFT scaling
python scripts/train_digits.py          # downloads MNIST once (OpenML), trains + evaluates all classical models
pip install torch                       # optional, for the CNN
python scripts/train_cnn.py --epochs 6  # CNN baseline -> docs/results/cnn.json
```

```python
import cv2, visionlab as vl
img = cv2.imread("data/images/noisy_sp_1.png", 0)
clean = vl.filters.adaptive_median_filter(img, max_ksize=7)
circles = vl.detection.hough_circles(cv2.Canny(img, 50, 150), r_min=20, r_max=60)
res = vl.omr.evaluate_sheet("data/omr/sheet.jpeg", "data/omr/answer_key.json")
```

## Repository layout

```
src/visionlab/   filters.py  frequency.py  detection.py  digits.py  omr.py  cnn.py
tests/           33 unit tests (reference-checked, property-based and known-answer)
scripts/         run_demos.py  benchmark.py  train_digits.py
data/            sample images (from the course assignments)
docs/            figures/ and results/*.json produced by the scripts
```

## Limitations

* `fft1/fft2` zero-pad to powers of two (so their output equals `numpy.fft.fft(x, n=next_pow2)`), they are not a general-length FFT (no Bluestein).
* The OMR layout constants (`OMRConfig`) are specific to the sample sheet; there is no perspective correction.
* Hough demo on the bowling-ball image still produces a few false positives — specular highlights give weak edges — so it is shown as a qualitative result only.
