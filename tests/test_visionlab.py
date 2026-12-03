import cv2
import numpy as np
import pytest

from visionlab import detection as D
from visionlab import digits, filters as F, frequency as Q

rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def photo():
    x = np.linspace(0, 255, 64)
    base = (np.add.outer(x, x) / 2).astype(np.uint8)
    cv2.rectangle(base, (10, 10), (40, 40), 220, -1)
    return base


# ------------------------------ filters ------------------------------------ #
def test_correlate_matches_opencv(photo):
    k = F.gaussian_kernel(5, 1.2)
    ref = cv2.filter2D(photo.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(F.correlate2d(photo, k) - ref).max() < 1e-2


@pytest.mark.parametrize("ksize", [3, 5, 7])
def test_median_matches_opencv(photo, ksize):
    noisy = photo.copy()
    noisy[rng.random(noisy.shape) < 0.05] = 255
    a, b = F.median_filter(noisy, ksize), cv2.medianBlur(noisy, ksize)
    p = ksize // 2  # borders differ (reflect vs replicate): compare the interior
    assert np.array_equal(a[p:-p, p:-p], b[p:-p, p:-p])


def test_min_max_ordering(photo):
    assert (F.min_filter(photo, 3) <= photo).all() and (F.max_filter(photo, 3) >= photo).all()


def test_adaptive_median_beats_median_on_dense_salt_pepper(photo):
    noisy = photo.copy()
    m = rng.random(photo.shape)
    noisy[m < 0.2] = 0
    noisy[m > 0.8] = 255
    err = lambda im: Q.rmse(im, photo)
    assert err(F.adaptive_median_filter(noisy, 7)) < err(F.median_filter(noisy, 3)) < err(noisy)


def test_adaptive_median_keeps_clean_pixels(photo):
    out = F.adaptive_median_filter(photo, 7)  # only pixels equal to a window extreme may change\n    assert (out != photo).mean() < 0.02 and np.abs(out.astype(int) - photo).max() <= 3


def test_laplacian_sharpening_is_special_case_of_usm(photo):
    for c in (0.1, 0.25, 0.5):
        a, b = F.laplacian_sharpen(photo, c), F.unsharp_mask(photo, 4 * c)
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 1  # rounding only


def test_bilateral_preserves_edges_better_than_gaussian():
    img = np.zeros((64, 64), np.uint8)
    img[:, 32:] = 200
    noisy = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    bil = F.bilateral_filter(noisy, 7, 30, 3)
    gau = F.gaussian_filter(noisy, 7, 3)
    step = lambda im: float(im[:, 32].mean() - im[:, 31].mean())  # sharpness of the edge
    assert step(bil) > step(gau)
    assert Q.rmse(bil, img) < Q.rmse(noisy, img)


def test_even_kernel_rejected(photo):
    with pytest.raises(ValueError):
        F.median_filter(photo, 4)


# ------------------------------ frequency ---------------------------------- #
@pytest.mark.parametrize("n", [1, 7, 64, 100])
def test_dft1_matches_numpy(n):
    x = rng.normal(size=n)
    assert np.allclose(Q.dft1(x), np.fft.fft(x))


@pytest.mark.parametrize("n", [8, 100, 256])
def test_fft1_matches_numpy_padded(n):
    x = rng.normal(size=n)
    assert np.allclose(Q.fft1(x), np.fft.fft(x, n=Q._next_pow2(n)))


def test_fft2_and_dft2_agree_with_numpy():
    a = rng.normal(size=(16, 32))
    assert np.allclose(Q.fft2(a), np.fft.fft2(a))
    assert np.allclose(Q.dft2(a), np.fft.fft2(a))
    assert np.allclose(Q.ifft2(Q.fft2(a)).real, a)


def test_fft_is_faster_than_dft():
    import time
    x = rng.normal(size=2048)
    t = time.perf_counter(); Q.dft1(x); t_dft = time.perf_counter() - t
    t = time.perf_counter(); Q.fft1(x); t_fft = time.perf_counter() - t
    assert t_fft < t_dft


@pytest.fixture(scope="module")
def scene():
    img = np.zeros((128, 128), np.uint8)
    cv2.circle(img, (40, 50), 20, 255, -1)
    cv2.rectangle(img, (70, 70), (110, 100), 180, -1)
    cv2.putText(img, "VL", (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 230, 3)
    return cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)


def test_wiener_restores_motion_blur(scene):
    psf = Q.motion_psf(11, 0)
    degraded = Q.blur(scene, psf, noise_sigma=0.5)
    otf = Q.psf_to_otf(psf, scene.shape)
    k, rows = Q.select_k(degraded, otf, scene)
    restored = Q.wiener_deconvolve(degraded, otf, k)
    assert Q.psnr(restored, scene) > Q.psnr(degraded, scene) + 3
    assert len(rows) == 8


def test_notch_removes_periodic_noise(scene):
    h, w = scene.shape
    y, x = np.mgrid[:h, :w]
    noisy = scene + 40 * np.sin(2 * np.pi * (12 * x / w + 5 * y / h))
    peaks = Q.find_spectral_peaks(noisy, n=1)
    cleaned = Q.notch_reject(noisy, peaks, radius=3)
    assert Q.rmse(cleaned, scene) < Q.rmse(noisy, scene) / 3


def test_butterworth_reduces_noise(scene):
    noisy = scene + rng.normal(0, 20, scene.shape)
    assert Q.rmse(Q.butterworth_lowpass(noisy, 25), scene) < Q.rmse(noisy, scene)


# ------------------------------ detection ---------------------------------- #
def test_otsu_matches_opencv():
    img = np.concatenate([rng.normal(60, 12, 5000), rng.normal(190, 15, 5000)])
    img = np.clip(img, 0, 255).astype(np.uint8).reshape(100, 100)
    _, t = D.otsu_threshold(img)
    t_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert abs(t - t_cv) <= 1


def test_adaptive_threshold_handles_gradient_illumination():
    x = np.linspace(40, 200, 200)
    img = np.tile(x, (100, 1))
    img[40:60, 20:180] -= 30  # darker band
    out = D.adaptive_mean_threshold(img.astype(np.uint8), 31, 5)
    assert out[50, 100] == 0 and out[10, 100] == 255 and out[80, 20] == 255


def test_hough_finds_circles():
    img = np.zeros((200, 300), np.uint8)
    truth = [(60, 70, 30), (180, 100, 40), (250, 150, 20)]
    for x, y, r in truth:
        cv2.circle(img, (x, y), r, 255, 1)
    found = D.hough_circles(img, 15, 45, 1, vote_frac=1.5, min_dist=25)
    assert len(found) == 3
    for x, y, r in truth:
        assert any(abs(fx - x) <= 2 and abs(fy - y) <= 2 and abs(fr - r) <= 2 for fx, fy, fr, _ in found)


def test_harris_finds_square_corners():
    img = np.zeros((100, 100), np.uint8)
    img[30:70, 30:70] = 255
    corners, _ = D.harris_corners(cv2.GaussianBlur(img, (5, 5), 1), rel_thresh=0.1, nms=9)
    assert len(corners) == 4
    for cx, cy in [(30, 30), (69, 30), (30, 69), (69, 69)]:
        assert any(abs(x - cx) <= 3 and abs(y - cy) <= 3 for x, y, _ in corners)


def test_thinning_preserves_topology():
    img = np.zeros((80, 80), np.uint8)
    cv2.rectangle(img, (10, 10), (70, 70), 255, 9)  # thick ring -> 1 component, 1 hole
    skel = D.zhang_suen_thinning(img)
    assert ((skel > 0) <= (img > 0)).all()
    assert 0 < (skel > 0).sum() < (img > 0).sum() / 5
    assert cv2.connectedComponents(skel)[0] - 1 == 1
    inv = cv2.connectedComponents(cv2.bitwise_not(skel), connectivity=4)[0] - 1
    assert inv == 2  # outside + enclosed hole


def test_minutiae_on_y_shape():
    s = np.zeros((60, 60), np.uint8)
    cv2.line(s, (30, 55), (30, 30), 255, 1)   # stem
    cv2.line(s, (30, 30), (10, 8), 255, 1)    # left arm
    cv2.line(s, (30, 30), (50, 8), 255, 1)    # right arm
    m = D.find_minutiae(D.zhang_suen_thinning(s), border=3, min_dist=6)
    kinds = sorted(k for k, _, _ in m)
    assert kinds.count("termination") == 3 and kinds.count("bifurcation") >= 1


# ------------------------------ cnn ---------------------------------------- #
def test_cnn_shapes_and_learns_toy_task():
    torch = pytest.importorskip("torch")
    from visionlab import cnn
    model = cnn.DigitCNN()
    assert model(cnn.to_tensor(np.zeros((4, 28, 28), np.uint8))).shape == (4, 10)
    # toy task: class 0 = dark image, class 1 = image with a bright square
    imgs = np.zeros((200, 28, 28), np.uint8)
    labels = np.zeros(200, int)
    imgs[100:, 8:20, 8:20] = 255
    labels[100:] = 1
    hist = cnn.fit(model, imgs, labels, epochs=3, augment=False)
    assert hist[-1] < hist[0]
    assert (cnn.predict(model, imgs) == labels).mean() > 0.95


# ------------------------------ digits ------------------------------------- #
def test_feature_vector_shape_and_finite():
    img = np.zeros((28, 28), np.uint8)
    cv2.ellipse(img, (14, 8), (5, 4), 0, 0, 360, 255, 2)   # draw an "8": two stacked loops
    cv2.ellipse(img, (14, 19), (6, 5), 0, 0, 360, 255, 2)
    f = digits.extract_features(img)
    assert f.shape == (digits.N_FEATURES,) and np.isfinite(f).all()
    assert f[8] == 2  # an '8' has two holes


def test_blank_image_does_not_crash():
    assert np.isfinite(digits.extract_features(np.zeros((28, 28), np.uint8))).all()


def test_knn_learns_separable_blobs():
    X = np.vstack([rng.normal(0, 1, (100, 5)), rng.normal(6, 1, (100, 5))])
    y = np.array([0] * 100 + [1] * 100)
    knn = digits.KNN(5).fit(X, y)
    Xt = np.vstack([rng.normal(0, 1, (30, 5)), rng.normal(6, 1, (30, 5))])
    assert (knn.predict(Xt) == np.array([0] * 30 + [1] * 30)).mean() > 0.97


def test_knn_matches_sklearn_unweighted_when_k1():
    from sklearn.neighbors import KNeighborsClassifier
    X, y = rng.normal(size=(300, 6)), rng.integers(0, 3, 300)
    Xt = rng.normal(size=(50, 6))
    mu, sd = X.mean(0), X.std(0) + 1e-10
    ref = KNeighborsClassifier(1).fit((X - mu) / sd, y).predict((Xt - mu) / sd)
    assert np.array_equal(digits.KNN(1).fit(X, y).predict(Xt), ref)



