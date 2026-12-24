"""结果导向诊断：先找误差大的图像对和 GT 点，再倒推是哪一级的问题。

对每一对图输出：
  - after_px（均值）、median、最大单点误差
  - 匹配数、内点数、内点率
  - 每个 GT 点附近 30px 内有多少关键点（③ 的支撑度）
  - 匹配在图像上的空间覆盖（4 象限占比）

判定规则：
  gt_support 低 (<0.6)        -> ③ 该处没有特征点
  gt_support 高 + 内点率低     -> ④ 匹配没配上
  内点率高 + 误差仍大          -> ⑤ 几何模型 / GT 本身
"""
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(r"E:\LaChi\Documents\大三上\生物医学图像处理\labfinal\具体工作文件夹")
sys.path.insert(0, str(ROOT / "demo"))

import main  # noqa: E402
from matching import match  # noqa: E402
from registration import register  # noqa: E402

PAIRS = sorted((ROOT / "train" / "images").glob("*_1.jpg"))
if len(sys.argv) > 1:                     # 调试时只跑前 N 对
    PAIRS = PAIRS[: int(sys.argv[1])]
SCALE = 1200.0 / 2912.0
SUPPORT_R = 30.0

rows = []
for p in PAIRS:
    key = p.stem[:-2]
    a = main.read_image(p)
    b = main.read_image(p.with_name(key + "_2.jpg"))
    g = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")

    xa, da = main.extract(a, False)
    xb, db = main.extract(b, False)
    xm, ym = match(xa, da, xb, db)
    _, inl, H = register(a, b, xm, ym)

    mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), H)[:, 0]
    per_err = np.linalg.norm(mapped - g[:, :2], axis=1)

    gt1200 = (g[:, :2] + 0.5) * SCALE - 0.5
    dmin, _ = cKDTree(xa).query(gt1200, k=1)
    support = float((dmin < SUPPORT_R).mean())

    quad = np.zeros(4)
    for qx, qy in zip(xm[:, 0], xm[:, 1]):
        quad[(1 if qx > 1456 else 0) + 2 * (1 if qy > 1456 else 0)] += 1
    quad = quad / max(quad.sum(), 1)

    rows.append(dict(key=key, after=float(per_err.mean()), median=float(np.median(per_err)),
                     worst=float(per_err.max()), worst_idx=int(per_err.argmax()),
                     matches=len(xm), inliers=len(inl),
                     inlier_ratio=len(inl) / max(len(xm), 1), support=support,
                     gt_min_dist=float(np.mean(dmin)), quad=quad))
    print(f"{key:5s} after={per_err.mean():6.3f} med={np.median(per_err):5.3f} "
          f"worst={per_err.max():7.2f}@{per_err.argmax():d} "
          f"match={len(xm):5d} inl={len(inl):5d} ({len(inl)/max(len(xm),1)*100:4.1f}%) "
          f"support={support*100:3.0f}% gtDist={np.mean(dmin):5.1f}", flush=True)

print()
print("=" * 96)
print("按误差排序（最差 8 对）")
print("=" * 96)
rows.sort(key=lambda r: -r["after"])
print(f"{'pair':6s} {'after':>7s} {'median':>7s} {'worst':>8s} {'内点率':>7s} {'支撑度':>7s} 诊断")
for r in rows[:8]:
    if r["support"] < 0.6:
        verdict = "③ GT 附近缺关键点"
    elif r["inlier_ratio"] < 0.5:
        verdict = "④ 匹配内点率低"
    else:
        verdict = "⑤ 几何残差 / GT"
    print(f"{r['key']:6s} {r['after']:7.3f} {r['median']:7.3f} {r['worst']:8.2f} "
          f"{r['inlier_ratio']*100:6.1f}% {r['support']*100:6.0f}% {verdict}")

arr = np.array([r["after"] for r in rows])
print()
print(f"总体: 均值 {arr.mean():.4f}  中位 {np.median(arr):.4f}  最差 {arr.max():.4f}  最好 {arr.min():.4f}")
print(f"GT 支撑度均值 {np.mean([r['support'] for r in rows])*100:.1f}%  "
      f"内点率均值 {np.mean([r['inlier_ratio'] for r in rows])*100:.1f}%  "
      f"GT 到最近关键点平均距离 {np.mean([r['gt_min_dist'] for r in rows]):.1f}px")
