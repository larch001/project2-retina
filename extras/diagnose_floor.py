"""决定性诊断：我们估的 H 距离"用 GT 自己拟合的最优 H"有多远。

  floor_px  = 用 10 个 GT 点最小二乘拟合单应后，GT 点的残差（模型下限）
  ours_px   = 我们流水线的 after_px
  gap       = ours - floor（这部分才是 ③④⑤ 真的还能改进的空间）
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
    src, dst = g[:, 2:], g[:, :2]

    H_gt, _ = cv.findHomography(src, dst, 0)          # 纯最小二乘，不用 RANSAC
    floor = np.linalg.norm(cv.perspectiveTransform(src[:, None, :].copy(), H_gt)[:, 0] - dst, axis=1).mean()

    xa, da = main.extract(a, False)
    xb, db = main.extract(b, False)
    xm, ym = match(xa, da, xb, db)
    _, inl, H = register(a, b, xm, ym)
    ours = np.linalg.norm(cv.perspectiveTransform(src[:, None, :].copy(), H)[:, 0] - dst, axis=1).mean()

    # 两个 H 在图像四角上的差异（像素），衡量几何是否一致
    corners = np.float32([[0, 0], [2911, 0], [0, 2911], [2911, 2911]])
    d_corner = np.linalg.norm(cv.perspectiveTransform(corners[:, None, :], H)[:, 0]
                              - cv.perspectiveTransform(corners[:, None, :], H_gt)[:, 0], axis=1).mean()

    rows.append(dict(key=key, floor=floor, ours=ours, gap=ours - floor, corner=float(d_corner)))
    print(f"{key:5s} 下限={floor:5.3f}  我们={ours:5.3f}  差距={ours-floor:+5.3f}  "
          f"两 H 在四角的差={d_corner:6.1f}px", flush=True)

print()
print("=" * 78)
rows.sort(key=lambda r: -r["gap"])
print(f"{'pair':6s} {'模型下限':>9s} {'我们':>8s} {'差距':>8s} {'四角差':>8s}  结论")
for r in rows:
    if r["gap"] < 0.3:
        verdict = "已到下限，改不动了"
    elif r["corner"] > 15:
        verdict = "H 本身偏了（⑤/③）"
    else:
        verdict = "可优化，但空间不大"
    print(f"{r['key']:6s} {r['floor']:9.3f} {r['ours']:8.3f} {r['gap']:8.3f} {r['corner']:8.1f}  {verdict}")

fl = np.array([r["floor"] for r in rows])
ou = np.array([r["ours"] for r in rows])
print()
print(f"平均：模型下限 {fl.mean():.4f}   我们 {ou.mean():.4f}   差距 {ou.mean()-fl.mean():+.4f}")
print(f"我们的成绩里有 {fl.mean()/ou.mean()*100:.0f}% 是数据/模型本身的下限，"
      f"{(ou.mean()-fl.mean())/ou.mean()*100:.0f}% 是流水线可以再争取的")