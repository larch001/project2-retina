"""v12 稀疏骨架点（15-35 个/图）的"图1 ↔ 图2"对比图。

对 20 对：左图 = _1 的点和编号，右图 = _2 的点和编号。
标题写：各几张点 + 匹配是否成功 + after_px（若成功）。
输出 reports/v12/<pair>_points.jpg、summary.csv。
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

OUT = ROOT / "reports" / "v12"
PAIRS = sorted(p.stem[:-2] for p in (ROOT / "train" / "images").glob("*_1.jpg"))
SCALE = 1200.0 / 2912.0


def main_entry():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in PAIRS:
        a = main.read_image(ROOT / "train" / "images" / f"{key}_1.jpg")
        b = main.read_image(ROOT / "train" / "images" / f"{key}_2.jpg")
        g = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")
        ga, _ = main.preprocess(a)
        gb, _ = main.preprocess(b)
        xa, da = main.extract(a, False)
        xb, db = main.extract(b, False)

        status, after = "无匹配", float("nan")
        try:
            xm, ym = main.match(xa, da, xb, db)
            _, inl, H = main.register(a, b, xm, ym)
            mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), H)[:, 0]
            after = float(np.linalg.norm(mapped - g[:, :2], axis=1).mean())
            status = f"matched {len(xm)} / inliers {len(inl)}"
        except Exception as exc:
            status = f"FAILED ({type(exc).__name__})"

        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        for ax, img, xy, tag in ((axes[0], ga, xa, "image_1 (fixed)"), (axes[1], gb, xb, "image_2 (moving)")):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.scatter(xy[:, 0] * SCALE, xy[:, 1] * SCALE, s=90, facecolors="none",
                       edgecolors="yellow", linewidths=1.6)
            for i in range(len(xy)):
                ax.text(xy[i, 0] * SCALE + 6, xy[i, 1] * SCALE, str(i), color="yellow", fontsize=8)
            ax.set_title(f"{key}  {tag}  n={len(xy)}")
            ax.axis("off")
        fig.suptitle(f"v12 skeleton keypoints  |  {key}  |  {status}  |  after_px={after:.3f}", fontsize=12)
        fig.tight_layout()
        fig.savefig(OUT / f"{key}_points.jpg", dpi=100)
        plt.close(fig)
        rows.append((key, len(xa), len(xb), status, round(after, 4) if after == after else ""))
        print(key, len(xa), len(xb), status, after, flush=True)

    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair", "n_points_1", "n_points_2", "status", "after_px"])
        w.writerows(rows)


if __name__ == "__main__":
    main_entry()


