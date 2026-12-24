"""重画③的关键点图：直接画在 1200 工作图上，并加一块放大图，避免看起来"稀"。"""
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
from feature_extraction import _bifurcations  # noqa: E402

OUT = ROOT / "reports" / "C-features-keypoints.png"


def main_entry():
    path = sorted((ROOT / "train" / "images").glob("*_1.jpg"))[0]
    image = main.read_image(path)
    gray, mask = main.preprocess(image)

    kp = cv.goodFeaturesToTrack(gray, 1600, 0.003, 10, mask=mask, blockSize=5)[:, 0]
    sift_kp, _ = cv.SIFT_create(nfeatures=4000).detectAndCompute(gray, mask)
    sift_xy = np.float32([k.pt for k in sift_kp])
    bif = np.float32(_bifurcations(gray, mask))

    fig, axes = plt.subplots(2, 2, figsize=(13, 13))
    ax = axes[0, 0]
    ax.imshow(gray, cmap="gray")
    ax.scatter(kp[:, 0], kp[:, 1], s=3, c="red", label=f"corners ({len(kp)})")
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("corners (baseline keypoints)")
    ax.axis("off")

    ax = axes[0, 1]
    ax.imshow(gray, cmap="gray")
    ax.scatter(sift_xy[:, 0], sift_xy[:, 1], s=3, c="lime", label=f"SIFT ({len(sift_xy)})")
    ax.scatter(bif[:, 0], bif[:, 1], s=6, c="cyan", label=f"bifurcations ({len(bif)})")
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("SIFT + vessel bifurcations (used)")
    ax.axis("off")

    y0, x0, size = 420, 480, 300          # 放大一块看细节
    ax = axes[1, 0]
    ax.imshow(gray[y0:y0 + size, x0:x0 + size], cmap="gray")
    sel = (sift_xy[:, 0] >= x0) & (sift_xy[:, 0] < x0 + size) & (sift_xy[:, 1] >= y0) & (sift_xy[:, 1] < y0 + size)
    ax.scatter(sift_xy[sel, 0] - x0, sift_xy[sel, 1] - y0, s=22, c="lime", label=f"SIFT in crop ({sel.sum()})")
    selb = (bif[:, 0] >= x0) & (bif[:, 0] < x0 + size) & (bif[:, 1] >= y0) & (bif[:, 1] < y0 + size)
    ax.scatter(bif[selb, 0] - x0, bif[selb, 1] - y0, s=26, c="cyan", label=f"bifurcation in crop ({selb.sum()})")
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title(f"zoom: 300x300 crop at ({x0},{y0})")
    ax.axis("off")

    ax = axes[1, 1]
    pts = np.vstack([sift_xy, bif]) if len(bif) else sift_xy
    gx = np.clip((pts[:, 0] / (gray.shape[1] / 4)).astype(int), 0, 3)
    gy = np.clip((pts[:, 1] / (gray.shape[0] / 4)).astype(int), 0, 3)
    grid = np.zeros((4, 4))
    for a, b in zip(gx, gy):
        grid[b, a] += 1
    ax.imshow(grid, cmap="viridis")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{int(grid[i, j])}", ha="center", va="center", color="w", fontsize=11)
    ax.set_title("keypoint count per 1/4 tile")
    ax.set_xticks([])
    ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(OUT, dpi=120)
    print(f"写入 {OUT.relative_to(ROOT)}")
    print(f"角点 {len(kp)} / SIFT {len(sift_xy)} / 分叉点 {len(bif)} / 合计 {len(sift_xy)+len(bif)}")
    print(f"放大块里: SIFT {sel.sum()} 个, 分叉 {selb.sum()} 个")


if __name__ == "__main__":
    main_entry()