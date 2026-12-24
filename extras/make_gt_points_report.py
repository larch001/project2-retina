# ruff: noqa
"""把助教 train/points 的 GT 控制点画在 ② B20 的着色分割图上。

输出（reports/助教控制点GT/）：
  <pair>_gt.jpg   左=image_1，右=image_2；同号为同一对 GT 点（1..10）
  gt_points.csv   每点的原图坐标、1200 坐标、到 B20 骨架/血管的距离
  README.md
"""
import csv
import sys
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import main  # noqa: E402
from segmentation import segment  # noqa: E402

OUT = ROOT / "reports" / "助教控制点GT"
PAIRS = sorted(p.stem[:-2] for p in (ROOT / "train" / "images").glob("*_1.jpg"))
SCALE = 2912.0 / 1200.0


def step2_overlay(gray, vessels, skeleton):
    overlay = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
    overlay[vessels > 0] = (0.6 * overlay[vessels > 0] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    overlay[skeleton > 0] = (255, 255, 0)
    return overlay


def main_entry():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in PAIRS:
        gt = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")
        frames = []
        for col, (tag, xcol) in enumerate((("image_1", 0), ("image_2", 2))):
            img = main.read_image(ROOT / "train" / "images" / f"{key}_{col + 1}.jpg")
            gray, mask = main.preprocess(img)
            vessels, skeleton = segment(gray, mask, "B20")
            q = (gt[:, xcol:xcol + 2] + 0.5) * (1200.0 / 2912.0) - 0.5
            skb = (skeleton > 0)
            vsb = (vessels > 0)
            # 到最近骨架/血管像素的欧氏距离
            sk_dist = cv.distanceTransform((~skb).astype(np.uint8), cv.DIST_L2, 5)
            v_dist = cv.distanceTransform((~vsb).astype(np.uint8), cv.DIST_L2, 5)
            xi = np.clip(np.rint(q[:, 0]).astype(int), 0, 1199)
            yi = np.clip(np.rint(q[:, 1]).astype(int), 0, 1199)
            for i in range(len(q)):
                rows.append([key, i + 1, col + 1, float(gt[i, xcol]), float(gt[i, xcol + 1]),
                             round(float(q[i, 0]), 2), round(float(q[i, 1]), 2),
                             round(float(sk_dist[yi[i], xi[i]]), 2), round(float(v_dist[yi[i], xi[i]]), 2),
                             int(skb[yi[i], xi[i]]), int(vsb[yi[i], xi[i]])])
            frames.append((tag, step2_overlay(gray, vessels, skeleton), q, mask))
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        for ax, (tag, overlay, q, mask) in zip(axes, frames):
            ax.imshow(overlay)
            for i, (x, y) in enumerate(q):
                ax.scatter(x, y, s=260, facecolors="none", edgecolors="white", linewidths=1.6)
                ax.scatter(x, y, s=260, facecolors="none", edgecolors="#ff00ff", linewidths=1.0)
                ax.text(x + 10, y + 10, str(i + 1), color="white", fontsize=13, weight="bold",
                        bbox=dict(boxstyle="circle,pad=0.22", fc="black", ec="none", alpha=0.65))
            ax.set_title(f"{tag}   GT points: 10  (same number = same GT pair)")
            ax.axis("off")
        fig.suptitle(f"{key} - TA ground-truth control points on B20 segmentation (red=vessels, yellow=skeleton)", fontsize=15)
        fig.tight_layout()
        fig.savefig(OUT / f"{key}_gt.jpg", dpi=95)
        plt.close(fig)
        print(key, "ok", flush=True)

    with (OUT / "gt_points.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair", "point_id", "image_no", "x_original", "y_original",
                    "x_1200", "y_1200", "dist_to_skeleton_px", "dist_to_vessel_px",
                    "on_skeleton", "on_vessel"])
        w.writerows(rows)

    on_sk = sum(int(r[9]) for r in rows)
    on_v = sum(int(r[10]) for r in rows)
    print("total GT points", len(rows), "on_skeleton", on_sk, "on_vessel", on_v)
    ds = np.array([r[7] for r in rows]); dv = np.array([r[8] for r in rows])
    for name, d in (("skeleton", ds), ("vessel", dv)):
        print(name, "dist: median %.1f  <=2: %d  <=5: %d  <=10: %d  max %.1f" %
              (np.median(d), int((d <= 2).sum()), int((d <= 5).sum()), int((d <= 10).sum()), d.max()))


if __name__ == "__main__":
    main_entry()
