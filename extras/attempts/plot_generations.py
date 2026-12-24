"""把每种尝试、每一代"提取出来的点"画在图上（不是指标曲线）。

对每代配置：在代表性配对（S08 易 / S54 中等 / S71 难）上检测关键点并画在灰度图上：
  - 绿色小点 = SIFT 关键点
  - 红色小点 = 血管分叉点
输出：
  reports/attempts_points/<尝试>_grid.jpg      （行=代，列=配对）
  reports/attempts_points/<尝试>/<代>_<配对>.jpg
"""
import sys
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))
import main  # noqa: E402
import feature_extraction as fe  # noqa: E402
from segmentation import segment  # noqa: E402

OUT = ROOT / "reports" / "attempts_points"
PAIRS = ["S08", "S54", "S71"]

# (标签, nfeatures, dedup, size, rootsift_flag)
ATTEMPTS = {
    "A_nfeatures": [
        ("A gen0: SIFT 4000", 4000, 10, 6.0),
        ("A gen1: SIFT 5000", 5000, 10, 6.0),
        ("A gen2: SIFT 6000", 6000, 10, 6.0),
        ("A gen3: SIFT 8000", 8000, 10, 6.0),
    ],
    "B_descriptor": [
        ("B gen0: SIFT 6000", 6000, 10, 6.0),
        ("B gen1: RootSIFT 6000 (same points, desc only)", 6000, 10, 6.0),
    ],
    "C_bifurcation": [
        ("C gen0: size6/dedup10", 6000, 10, 6.0),
        ("C gen1: size10/dedup10", 6000, 10, 10.0),
        ("C gen2: size6/dedup6", 6000, 6, 6.0),
        ("C gen3: size6/dedup14", 6000, 14, 6.0),
    ],
}


def detect(gray, mask, nfeatures, dedup, size):
    sift = cv.SIFT_create(nfeatures=nfeatures)
    kps, desc = sift.detectAndCompute(gray, mask)
    sift_xy = np.float32([k.pt for k in kps]) if kps else np.zeros((0, 2), np.float32)

    # 分叉点：按当前 dedup 参数
    fe.BIFUR_DEDUP = dedup
    skeleton = segment(gray, mask)[1]
    junc = np.float32(fe._junctions(skeleton)) if skeleton is not None else np.zeros((0, 2), np.float32)
    return sift_xy, junc


def draw(ax, gray, sift_xy, junc, title):
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
    if len(sift_xy):
        ax.scatter(sift_xy[:, 0], sift_xy[:, 1], s=0.6, c="lime", alpha=0.55, linewidths=0)
    if len(junc):
        ax.scatter(junc[:, 0], junc[:, 1], s=2.5, c="red", alpha=0.9, linewidths=0)
    ax.set_title(f"{title}\nSIFT {len(sift_xy)} + bifur {len(junc)} = {len(sift_xy)+len(junc)}", fontsize=9)
    ax.axis("off")


def main_entry():
    OUT.mkdir(parents=True, exist_ok=True)
    # 预加载 3 张图
    cache = {}
    for key in PAIRS:
        p = ROOT / "train" / "images" / f"{key}_1.jpg"
        img = main.read_image(p)
        gray, mask = main.preprocess(img)
        cache[key] = (gray, mask)

    for attempt, gens in ATTEMPTS.items():
        (OUT / attempt).mkdir(parents=True, exist_ok=True)
        nrow, ncol = len(gens), len(PAIRS)
        fig, axes = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 5.5 * nrow))
        if nrow == 1:
            axes = axes[None, :]
        for i, (label, nf, dedup, size) in enumerate(gens):
            for j, key in enumerate(PAIRS):
                gray, mask = cache[key]
                sift_xy, junc = detect(gray, mask, nf, dedup, size)
                ax = axes[i][j]
                draw(ax, gray, sift_xy, junc, f"{label}  [{key}]")
                # 单独存一张
                fig2, ax2 = plt.subplots(figsize=(7, 7))
                draw(ax2, gray, sift_xy, junc, f"{label}  [{key}]")
                fig2.tight_layout()
                fig2.savefig(OUT / attempt / f"{label.split(':')[0].replace(' ', '_')}_{key}.jpg", dpi=100)
                plt.close(fig2)
            print(f"{attempt} {label} done", flush=True)
        fig.tight_layout()
        grid = OUT / f"{attempt}_grid.jpg"
        fig.savefig(grid, dpi=90)
        plt.close(fig)
        print("写入", grid.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main_entry()
