"""OMR (optical mark recognition) sheet evaluation: Hough bubbles -> grid -> marks.

Unlike a naive pipeline, the fill threshold is chosen *without* looking at the
answer key (Otsu on the fill-ratio distribution), so scores are an honest
estimate rather than a tuned one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detection import otsu_threshold


@dataclass
class OMRConfig:
    # Hough bubble detector
    dp: float = 1.2
    min_dist: int = 15
    param1: int = 80
    param2: int = 17
    min_radius: int = 6
    max_radius: int = 14
    # sheet layout, as fractions of the image
    answer_y: tuple = (0.318, 0.842)
    answer_x: tuple = (0.21, 0.95)
    roll_y: tuple = (0.15, 0.32)
    roll_x: tuple = (0.03, 0.224)
    columns: int = 5
    questions_per_column: int = 30
    options: int = 4
    roll_rows: int = 10
    roll_max_columns: int = 12
    min_bubbles_per_roll_col: int = 5
    roll_fill_threshold: float = 0.40
    marks: tuple = (4.0, -1.0, -0.5)  # correct, incorrect, unattempted

    @property
    def total_questions(self) -> int:
        return self.columns * self.questions_per_column


@dataclass
class OMRResult:
    roll_number: str
    answers: dict = field(default_factory=dict)  # q -> 'A'..'D' | None
    threshold: float = 0.0
    n_bubbles: int = 0
    score: dict | None = None


def preprocess(path: str):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    den = cv2.fastNlMeansDenoising(gray, None, h=5, templateWindowSize=7, searchWindowSize=21)
    blur = cv2.GaussianBlur(den, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=2)
    return img, gray, binary


def _crop(arr, ys, xs):
    h, w = arr.shape[:2]
    y0, y1, x0, x1 = int(h * ys[0]), int(h * ys[1]), int(w * xs[0]), int(w * xs[1])
    return arr[y0:y1, x0:x1], (y0, x0)


def detect_bubbles(gray, binary, cfg: OMRConfig):
    g = cv2.medianBlur(gray, 5)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=cfg.dp, minDist=cfg.min_dist,
                         param1=cfg.param1, param2=cfg.param2,
                         minRadius=cfg.min_radius, maxRadius=cfg.max_radius)
    if c is None:
        return []
    out = []
    for x, y, r in np.rint(c[0]).astype(int):
        mask = np.zeros(binary.shape, np.uint8)
        cv2.circle(mask, (int(x), int(y)), int(r), 255, -1)
        fill = cv2.countNonZero(cv2.bitwise_and(binary, mask)) / (np.pi * r * r)
        out.append({"x": int(x), "y": int(y), "r": int(r), "fill": float(fill)})
    return out


def cluster_1d(values, n, iters=25):
    """1-D k-means with evenly spaced initial centres (robust for grid layouts)."""
    v = np.sort(np.asarray(values, float))
    if len(v) == 0:
        return []
    if len(v) <= n:
        return [[x] for x in v]
    centers = np.linspace(v.min(), v.max(), n)
    for _ in range(iters):
        a = np.abs(v[:, None] - centers[None]).argmin(1)
        new = np.array([v[a == k].mean() if (a == k).any() else centers[k] for k in range(n)])
        if np.allclose(new, centers, atol=0.5):
            break
        centers = new
    a = np.abs(v[:, None] - centers[None]).argmin(1)
    return [v[a == k].tolist() for k in range(n) if (a == k).any()]


def read_roll_number(bubbles, cfg: OMRConfig) -> str:
    xc = [np.mean(c) for c in cluster_1d([b["x"] for b in bubbles], cfg.roll_max_columns)]
    cols = [[] for _ in xc]
    for b in bubbles:
        cols[int(np.abs(np.array(xc) - b["x"]).argmin())].append(b)
    cols = sorted((g for g in cols if len(g) >= cfg.min_bubbles_per_roll_col),
                  key=lambda g: np.mean([b["x"] for b in g]))
    ys = [b["y"] for g in cols for b in g]
    rows = sorted(np.mean(c) for c in cluster_1d(ys, cfg.roll_rows))
    digits = []
    for g in cols:
        best_fill, best_row = -1.0, None
        for i, yc in enumerate(rows):
            near = [b for b in g if abs(b["y"] - yc) <= 0.4 * np.median(np.diff(rows))]
            if near:
                f = max(b["fill"] for b in near)
                if f > best_fill:
                    best_fill, best_row = f, i
        digits.append(str(best_row) if best_row is not None and best_fill >= cfg.roll_fill_threshold else "X")
    return "".join(digits).strip("X")


def build_grid(bubbles, cfg: OMRConfig):
    """Cluster bubbles into columns -> rows -> options; synthesise missing ones."""
    xc = sorted(np.mean(c) for c in cluster_1d([b["x"] for b in bubbles], cfg.columns))
    cols = [[] for _ in xc]
    for b in bubbles:
        cols[int(np.abs(np.array(xc) - b["x"]).argmin())].append(b)
    grid = {}
    for ci, col in enumerate(cols):
        if not col:
            continue
        opt_x = sorted(np.mean(c) for c in cluster_1d([b["x"] for b in col], cfg.options))
        row_groups = cluster_1d([b["y"] for b in col], cfg.questions_per_column)
        row_groups.sort(key=np.mean)
        for qi, rg in enumerate(row_groups):
            ys = set(rg)
            row = [b for b in col if b["y"] in ys]
            slots: dict[int, dict] = {}
            for b in sorted(row, key=lambda b: -b["fill"]):
                slots.setdefault(int(np.abs(np.array(opt_x) - b["x"]).argmin()), b)
            fills = [slots[i]["fill"] if i in slots else 0.0 for i in range(len(opt_x))]
            if len(fills) == cfg.options:
                grid[ci * cfg.questions_per_column + qi + 1] = fills
    return grid


def fill_threshold(grid) -> float:
    """Unsupervised threshold: Otsu over all fill ratios, clipped to a sane range."""
    f = np.array([x for fills in grid.values() for x in fills])
    if f.size == 0:
        return 0.5
    _, t = otsu_threshold(np.clip(f * 255, 0, 255).astype(np.uint8))
    return float(np.clip(t / 255.0, 0.25, 0.75))


def read_answers(grid, thr):
    ans = {}
    for q, fills in grid.items():
        marked = [i for i, f in enumerate(fills) if f > thr]
        ans[q] = "ABCD"[max(marked, key=lambda i: fills[i])] if marked else None
    return ans


def score(answers: dict, key: dict, cfg: OMRConfig) -> dict:
    ok, bad, skip = 0, 0, 0
    for q in range(1, cfg.total_questions + 1):
        k = key.get(str(q))
        if k is None:
            continue
        a = answers.get(q)
        if a is None:
            skip += 1
        elif a == k:
            ok += 1
        else:
            bad += 1
    c, i, u = cfg.marks
    return {"correct": ok, "incorrect": bad, "unattempted": skip,
            "total_marks": ok * c + bad * i + skip * u}


def evaluate_sheet(image_path: str, key_path: str | None = None, cfg: OMRConfig | None = None) -> OMRResult:
    cfg = cfg or OMRConfig()
    _, gray, binary = preprocess(image_path)
    rg, _ = _crop(gray, cfg.roll_y, cfg.roll_x)
    rb, _ = _crop(binary, cfg.roll_y, cfg.roll_x)
    roll = read_roll_number(detect_bubbles(rg, rb, cfg), cfg)
    ag, _ = _crop(gray, cfg.answer_y, cfg.answer_x)
    ab, _ = _crop(binary, cfg.answer_y, cfg.answer_x)
    bubbles = detect_bubbles(ag, ab, cfg)
    grid = build_grid(bubbles, cfg)
    thr = fill_threshold(grid)
    res = OMRResult(roll, read_answers(grid, thr), thr, len(bubbles))
    if key_path:
        with open(key_path) as f:
            res.score = score(res.answers, json.load(f), cfg)
    return res
