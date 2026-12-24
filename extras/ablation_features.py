"""模块 ③ 特征点：消融实验（可复现）。

    uv run python extras/ablation_features.py          # 全部 8 组，约 15 分钟
    uv run python extras/ablation_features.py --quick  # 关键 4 组，约 6 分钟

输出：reports/C-features-ablation.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))

import main  # noqa: E402
from segmentation import segment  # noqa: E402

OUT = ROOT / "reports" / "C-features-ablation.csv"
PAIRS = sorted((ROOT / "train" / "images").glob("*_1.jpg"))
GT = ROOT / "train" / "points"


def to_orig(xy, gray_shape, orig_shape):
    scale = np.array(orig_shape[1::-1], np.float32) / np.array(gray_shape[::-1], np.float32)
    return (xy + 0.5) * scale - 0.5


def normalize(desc):
    desc = desc.astype(np.float32)
    return desc / (np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8)


def patch_desc(gray, pts, window):
    patches = [cv.resize(cv.getRectSubPix(gray, (window, window), (float(x), float(y))), (15, 15),
                         interpolation=cv.INTER_AREA) for x, y in pts]
    desc = np.array(patches, np.float32).reshape(len(pts), -1)
    desc -= desc.mean(1, keepdims=True)
    return normalize(desc)


def corners(gray, mask):
    kp = cv.goodFeaturesToTrack(gray, 1600, 0.003, 10, mask=mask, blockSize=5)
    return kp[:, 0].astype(np.float32)


def bifurcation_points(gray, mask, dedup=10):
    _, skeleton = segment(gray, mask)
    nb = cv.filter2D((skeleton > 0).astype(np.float32), -1, np.ones((3, 3), np.float32))
    ys, xs = np.where((skeleton > 0) & (nb >= 4))
    seen, pts = set(), []
    for x, y in zip(xs, ys):
        cell = (int(x) // dedup, int(y) // dedup)
        if cell not in seen:
            seen.add(cell)
            pts.append((float(x), float(y)))
    return np.float32(pts) if pts else np.zeros((0, 2), np.float32)


def sift_xy_desc(gray, mask, nfeatures):
    sift = cv.SIFT_create(nfeatures=nfeatures)
    kp, desc = sift.detectAndCompute(gray, mask)
    if not kp:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), sift
    return np.float32([k.pt for k in kp]), normalize(desc), sift


def make_feature_fn(kind, window=51, nfeatures=4000, with_bifur=False):
    if kind == "corner":
        def fn(gray, mask, original_shape):
            pts = corners(gray, mask)
            return to_orig(pts, gray.shape, original_shape), patch_desc(gray, pts, window)
        return fn
    if kind == "bifur":
        def fn(gray, mask, original_shape):
            pts = bifurcation_points(gray, mask)
            if len(pts) < 4:
                raise ValueError('too few bifurcations')
            return to_orig(pts, gray.shape, original_shape), patch_desc(gray, pts, window)
        return fn

    def fn(gray, mask, original_shape):
        xy, desc, sift = sift_xy_desc(gray, mask, nfeatures)
        if len(xy) < 4:
            raise ValueError('too few keypoints')
        if with_bifur:
            pts = bifurcation_points(gray, mask)
            if len(pts):
                _, extra = sift.compute(gray, [cv.KeyPoint(x, y, 6.0) for x, y in pts])
                if extra is not None and len(extra) == len(pts):
                    xy = np.vstack([xy, pts])
                    desc = np.vstack([desc, normalize(extra)])
        return to_orig(xy, gray.shape, original_shape), desc

    return fn


FULL = [
    ("corner", "角点 + 31 窗口", dict(kind="corner", window=31)),
    ("corner", "角点 + 51 窗口", dict(kind="corner", window=51)),
    ("corner", "角点 + 71 窗口", dict(kind="corner", window=71)),
    ("bifur", "分叉点 + 51 窗口", dict(kind="bifur", window=51)),
    ("sift", "SIFT 3000", dict(kind="sift", nfeatures=3000)),
    ("sift", "SIFT 4000", dict(kind="sift", nfeatures=4000)),
    ("sift", "SIFT 6000", dict(kind="sift", nfeatures=6000)),
    ("fusion", "SIFT 4000 + 分叉点（采用）", dict(kind="sift", nfeatures=4000, with_bifur=True)),
]
QUICK = [c for c in FULL if c[1] in
         ("角点 + 51 窗口", "分叉点 + 51 窗口", "SIFT 4000", "SIFT 4000 + 分叉点（采用）")]


def evaluate(name, kwargs):
    main.features = make_feature_fn(**kwargs)
    sample = main.read_image(PAIRS[0])
    gray, mask = main.preprocess(sample)
    try:
        nkp_sample = len(main.features(gray, mask, sample.shape)[0])
    except Exception:
        nkp_sample = 0
    rows = []
    for p in PAIRS:
        key = p.stem[:-2]
        try:
            a = main.read_image(p)
            b = main.read_image(p.with_name(key + "_2.jpg"))
            g = np.loadtxt(GT / f"control_points_{key}.txt")
            _, _, H = main.process(a, b)
            mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), H)[:, 0]
            rows.append((key, nkp_sample, np.linalg.norm(mapped - g[:, :2], axis=1).mean()))
        except Exception as exc:
            rows.append((key, 0, float("nan")))
            print(f"    {key} FAILED {exc!r}", flush=True)
    err = np.array([r[2] for r in rows], float)
    ok = np.isfinite(err).sum()
    print(f"{name:28s} {ok:2d}/{len(rows)}  关键点={np.mean([r[1] for r in rows]):6.0f}  "
          f"after_px={np.nanmean(err):7.4f}", flush=True)
    return name, ok, float(np.mean([r[1] for r in rows])), float(np.nanmean(err))


def main_entry():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    configs = QUICK if args.quick else FULL
    OUT.parent.mkdir(exist_ok=True)

    print(f"{'方案':28s} {'成功':>6s} {'关键点':>9s}  {'after_px':>9s}")
    print("-" * 60)
    results = [evaluate(name, kw) for _, name, kw in [(c[0], c[1], c[2]) for c in configs]]

    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "pairs_ok", "mean_keypoints", "after_px"])
        writer.writerows(results)
    print(f"\n已写入 {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main_entry()