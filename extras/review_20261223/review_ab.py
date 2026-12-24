# ruff: noqa
"""复核 A 的 blend 与 B 的 B20：在合并后的代码上重测。"""
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))

import main  # noqa: E402
import segmentation  # noqa: E402
from preprocessing import preprocess as preprocess_new  # noqa: E402
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('prep_a', Path(__file__).with_name('prep_a.py'))
prep_a = _ilu.module_from_spec(_spec); _spec.loader.exec_module(prep_a)
preprocess_illumination_corrected = prep_a.preprocess_illumination_corrected

PAIRS = sorted((ROOT / "train" / "images").glob("*_1.jpg"))


def run(label, use_vessels=False):
    errs, t0 = [], time.perf_counter()
    for p in PAIRS:
        key = p.stem[:-2]
        a = main.read_image(p)
        b = main.read_image(p.with_name(key + "_2.jpg"))
        g = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")
        _, _, H = main.process(a, b, use_vessels)
        mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), H)[:, 0]
        errs.append(np.linalg.norm(mapped - g[:, :2], axis=1).mean())
    print(f"{label:34s} {len(errs):2d}/20  after_px={np.mean(errs):.4f}  用时 {time.perf_counter()-t0:.0f}s", flush=True)
    return np.mean(errs)


print("=== A：blend 复测（主线）===")
main.preprocess = lambda im: preprocess_illumination_corrected(im, blend=0.0)
run("blend=0（应等于 equalizeHist）")
main.preprocess = lambda im: preprocess_illumination_corrected(im, blend=0.25)
run("blend=0.25")
main.preprocess = lambda im: preprocess_illumination_corrected(im, blend=0.55)
run("blend=0.55（A 的默认）")

print()
print("=== B：B20 在血管路线上的效果 ===")
main.preprocess = preprocess_new
segmentation.ACTIVE_METHOD = "C"
run("血管路线 method=C（默认）", use_vessels=True)
segmentation.ACTIVE_METHOD = "B20"
run("血管路线 method=B20", use_vessels=True)

# B20 的分割质量统计
print()
print("=== 分割质量（前 5 张图）===")
for method in ("C", "B20"):
    segmentation.ACTIVE_METHOD = method
    area, skel, branch = [], [], []
    for p in PAIRS[:5]:
        img = main.read_image(p)
        gray, mask = preprocess_new(img)
        t0 = time.perf_counter()
        vessels, skeleton = segmentation.segment(gray, mask)
        dt = time.perf_counter() - t0
        nb = cv.filter2D((skeleton > 0).astype(np.float32), -1, np.ones((3, 3), np.float32))
        area.append((vessels > 0).mean())
        skel.append((skeleton > 0).sum())
        branch.append(int(((skeleton > 0) & (nb >= 4)).sum()))
    print(f"{method:4s} 血管覆盖率 {np.mean(area)*100:5.1f}%  骨架像素 {np.mean(skel):7.0f}  "
          f"分叉点 {np.mean(branch):7.0f}  单张 {dt:.2f}s")

