# ruff: noqa
"""C 的改进实验：特征点数下调 + 3px 去重。在 main+B 上测。"""
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))

import main  # noqa: E402
import feature_extraction as fe  # noqa: E402

PAIRS = sorted((ROOT / "train" / "images").glob("*_1.jpg"))
ORIG_FEATURES = fe.features


def run(label):
    errs, nkp, t0 = [], [], time.perf_counter()
    for p in PAIRS:
        key = p.stem[:-2]
        a = main.read_image(p)
        b = main.read_image(p.with_name(key + "_2.jpg"))
        g = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")
        x, _ = main.extract(a, False)
        nkp.append(len(x))
        _, _, H = main.process(a, b)
        mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), H)[:, 0]
        errs.append(np.linalg.norm(mapped - g[:, :2], axis=1).mean())
    print(f"{label:30s} {len(errs):2d}/20  after_px={np.mean(errs):.4f}  "
          f"平均关键点={np.mean(nkp):.0f}  用时 {time.perf_counter()-t0:.0f}s", flush=True)


def dedup_wrapper(orig, cell=3):
    def fn(gray, mask, original_shape):
        xy, desc = orig(gray, mask, original_shape)
        # 原图坐标 -> 1200 坐标去做网格判定
        scale = np.array(original_shape[1::-1], np.float32) / np.array(gray.shape[::-1], np.float32)
        gx = (xy[:, 0] + 0.5) / scale[0]
        gy = (xy[:, 1] + 0.5) / scale[1]
        seen, keep = set(), []
        for i, (x, y) in enumerate(zip(gx, gy)):
            k = (int(x) // cell, int(y) // cell)
            if k not in seen:
                seen.add(k)
                keep.append(i)
        return xy[keep], desc[keep]
    return fn


for label, nf, cell in (("4000 点（当前）", 4000, 0), ("2500 点", 2500, 0), ("2000 点", 2000, 0), ("4000 点 + 3px 去重", 4000, 3)):
    fe.NFEATURES = nf
    main.features = ORIG_FEATURES if not cell else dedup_wrapper(ORIG_FEATURES, cell)
    run(label)
fe.NFEATURES = 4000
main.features = ORIG_FEATURES

