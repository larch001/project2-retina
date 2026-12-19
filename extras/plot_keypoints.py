"""画出 ③ 的三种关键点分布，用于报告插图。

    uv run python extras/plot_keypoints.py

输出：reports/C-features-keypoints.png
"""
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

FIGURE = ROOT / "reports" / "C-features-keypoints.png"


def main_entry():
    path = sorted((ROOT / "train" / "images").glob("*_1.jpg"))[0]
    image = main.read_image(path)
    gray, mask = main.preprocess(image)
    scale = np.array(image.shape[1::-1], np.float32) / np.array(gray.shape[::-1], np.float32)

    kp = cv.goodFeaturesToTrack(gray, 1600, 0.003, 10, mask=mask, blockSize=5)[:, 0]
    corners = (kp + 0.5) * scale - 0.5

    sift = cv.SIFT_create(nfeatures=4000)
    keypoints, _ = sift.detectAndCompute(gray, mask)
    sift_xy = (np.float32([k.pt for k in keypoints]) + 0.5) * scale - 0.5

    bifur = (np.float32(_bifurcations(gray, mask)) + 0.5) * scale - 0.5

    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(cv.cvtColor(gray, cv.COLOR_GRAY2RGB))
    axes[0].set_title("preprocessed gray (1200x1200)")
    axes[1].imshow(rgb)
    axes[1].scatter(corners[:, 0], corners[:, 1], s=4, c="red", label=f"corners ({len(corners)})")
    axes[1].scatter(sift_xy[:, 0], sift_xy[:, 1], s=4, c="lime", label=f"SIFT ({len(sift_xy)})")
    axes[1].scatter(bifur[:, 0], bifur[:, 1], s=6, c="cyan", label=f"bifurcations ({len(bifur)})")
    axes[1].legend(loc="lower left", fontsize=9)
    axes[1].set_title("keypoints on the original image")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=130)
    print(f"已写入 {FIGURE.relative_to(ROOT)}")
    print(f"角点 {len(corners)} / SIFT {len(sift_xy)} / 分叉点 {len(bifur)}")


if __name__ == "__main__":
    main_entry()