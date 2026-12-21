"""剩下的 0.4px 该算在谁头上：比较不同估计方式能多接近下限。

  current : MAGSAC 10（现在的实现）
  ls_all  : 对所有匹配做最小二乘（不用 RANSAC 选点）
  refit   : 用 current 的内点再做一次最小二乘（经典"内点重估"）
"""
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(r"E:\LaChi\Documents\大三上\生物医学图像处理\labfinal\具体工作文件夹")
sys.path.insert(0, str(ROOT / "demo"))

import main  # noqa: E402
from matching import match  # noqa: E402

METHODS = [("current MAGSAC10", "magsac", 10), ("LS 全部匹配", "ls", 0), ("内点重估", "refit", 0)]
acc = {m[0]: [] for m in METHODS}
floors = []
for p in sorted((ROOT / "train" / "images").glob("*_1.jpg")):
    key = p.stem[:-2]
    a = main.read_image(p)
    b = main.read_image(p.with_name(key + "_2.jpg"))
    g = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")
    src, dst = g[:, 2:], g[:, :2]

    H_gt, _ = cv.findHomography(src, dst, 0)
    floors.append(np.linalg.norm(cv.perspectiveTransform(src[:, None, :].copy(), H_gt)[:, 0] - dst, axis=1).mean())

    xa, da = main.extract(a, False)
    xb, db = main.extract(b, False)
    xm, ym = match(xa, da, xb, db)

    for name, kind, th in METHODS:
        try:
            if kind == "magsac":
                cv.setRNGSeed(0)
                H, mask = cv.findHomography(ym, xm, cv.USAC_MAGSAC, th)
            elif kind == "ls":
                H, _ = cv.findHomography(ym, xm, 0)
            else:
                cv.setRNGSeed(0)
                H, mask = cv.findHomography(ym, xm, cv.USAC_MAGSAC, 10)
                if H is None:
                    raise ValueError("no H")
                keep = mask.ravel().astype(bool)
                H, _ = cv.findHomography(ym[keep], xm[keep], 0)
            if H is None:
                raise ValueError("no H")
            err = np.linalg.norm(cv.perspectiveTransform(src[:, None, :].copy(), H)[:, 0] - dst, axis=1).mean()
            acc[name].append(err)
        except Exception as exc:
            print("   ", key, name, repr(exc))

print(f"{'估计方式':20s} {'成功':>5s} {'after_px':>9s} {'距下限':>8s}")
print("-" * 48)
fl = np.mean(floors)
print(f"{'模型下限(GT拟合)':20s} {len(floors):>3d}/20 {fl:>9.4f} {0:>8.4f}")
for name, _, _ in METHODS:
    v = np.array(acc[name])
    print(f"{name:20s} {len(v):>3d}/20 {v.mean():>9.4f} {v.mean()-fl:>+8.4f}")