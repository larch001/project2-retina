"""把 after_px 拆成三部分：整体平移偏差 / 仿射(旋转缩放) / 局部残差。

残差 r_i = mapped_i - gt_i
  1. 平均向量 b = mean(r)        -> 整体平移偏差（坐标约定、全局偏移）
  2. 对 (x, y) 回归 r = A*[x,y] + b -> 仿射部分（旋转/缩放/剪切误差）
  3. 剩下 |r - (A*[x,y]+b)|      -> 局部残差（GT 标注噪声、局部形变）
"""
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(r"E:\LaChi\Documents\大三上\生物医学图像处理\labfinal\具体工作文件夹")
sys.path.insert(0, str(ROOT / "demo"))

import main  # noqa: E402
from matching import match  # noqa: E402
from registration import register  # noqa: E402

rows = []
for p in sorted((ROOT / "train" / "images").glob("*_1.jpg")):
    key = p.stem[:-2]
    a = main.read_image(p)
    b = main.read_image(p.with_name(key + "_2.jpg"))
    g = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")

    xa, da = main.extract(a, False)
    xb, db = main.extract(b, False)
    xm, ym = match(xa, da, xb, db)
    _, inl, H = register(a, b, xm, ym)

    mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), H)[:, 0]
    resid = mapped - g[:, :2]                      # (10, 2)
    mag = np.linalg.norm(resid, axis=1)

    bias = resid.mean(0)                           # 平移偏差
    # 仿射回归：resid = [x, y, 1] @ M
    design = np.c_[g[:, :2], np.ones(len(g))]
    coef, *_ = np.linalg.lstsq(design, resid, rcond=None)
    affine_part = design @ coef
    local = resid - affine_part
    affine_mag = np.linalg.norm(affine_part, axis=1).mean()
    local_mag = np.linalg.norm(local, axis=1).mean()

    # 局部残差里最大的那个点
    worst_local = int(np.linalg.norm(local, axis=1).argmax())
    rows.append(dict(key=key, mag=mag.mean(), bias=np.linalg.norm(bias),
                     bias_dir=bias, affine=affine_mag, local=local_mag,
                     worst_local=worst_local, local_worst=float(np.linalg.norm(local, axis=1).max())))
    print(f"{key:5s} |r|={mag.mean():5.3f}  平移偏差={np.linalg.norm(bias):5.3f} "
          f"({bias[0]:+5.2f},{bias[1]:+5.2f})  仿射={affine_mag:5.3f}  局部={local_mag:5.3f} "
          f"最差局部点@{worst_local} ({np.linalg.norm(local, axis=1).max():5.2f})", flush=True)

print()
print("=" * 104)
print("按误差排序，看每一对的误差主要由哪一项构成")
print("=" * 104)
rows.sort(key=lambda r: -r["mag"])
print(f"{'pair':6s} {'|r|':>6s} {'平移':>6s} {'仿射':>6s} {'局部':>6s}  主要来源")
for r in rows:
    parts = {"平移偏差": r["bias"], "仿射(旋转/缩放)": r["affine"], "局部噪声": r["local"]}
    main_part = max(parts, key=parts.get)
    print(f"{r['key']:6s} {r['mag']:6.3f} {r['bias']:6.3f} {r['affine']:6.3f} {r['local']:6.3f}  {main_part}")

print()
print(f"平均: |r|={np.mean([r['mag'] for r in rows]):.3f}  "
      f"平移={np.mean([r['bias'] for r in rows]):.3f}  "
      f"仿射={np.mean([r['affine'] for r in rows]):.3f}  "
      f"局部={np.mean([r['local'] for r in rows]):.3f}")
allbias = np.array([r["bias_dir"] for r in rows])
print(f"平移偏差方向: x 中位数 {np.median(allbias[:,0]):+.2f}  y 中位数 {np.median(allbias[:,1]):+.2f}  "
      f"（若都在同一方向，说明是坐标约定问题而非随机误差）")