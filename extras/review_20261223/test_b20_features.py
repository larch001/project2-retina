# ruff: noqa
"""测试：用 B20 的干净骨架给 ③ 提供分叉点，主线会不会变好。"""
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))

import main  # noqa: E402
import segmentation  # noqa: E402

PAIRS = sorted((ROOT / "train" / "images").glob("*_1.jpg"))

for method in ("C", "B20"):
    segmentation.ACTIVE_METHOD = method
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
    print(f"主线 + {method:4s} 骨架: {len(errs):2d}/20  after_px={np.mean(errs):.4f}  "
          f"平均关键点={np.mean(nkp):.0f}  用时 {time.perf_counter()-t0:.0f}s", flush=True)

