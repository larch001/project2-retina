# ruff: noqa
"""v21 特征点可视化（全部交叉点 + 端点）：复用 ② 的 B20 着色。

每对：
  <pair>_crossings.jpg   左=image_1 右=image_2，所有交叉点（青 X / 绿 Y）与特殊点（品红端点）
  zoom/<pair>_1_top12.jpg、<pair>_2_top12.jpg   前 12 个高质量点的 280x280 放大（抽样看图用）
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
import feature_extraction as fe  # noqa: E402
from segmentation import segment  # noqa: E402

OUT = ROOT / "reports" / "v23_crossings"
PAIRS = sorted(p.stem[:-2] for p in (ROOT / "train" / "images").glob("*_1.jpg"))
SCALE = 2912.0 / 1200.0


def step2_overlay(gray, vessels, skeleton):
    overlay = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
    overlay[vessels > 0] = (0.6 * overlay[vessels > 0] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    overlay[skeleton > 0] = (255, 255, 0)
    return overlay


def color(arm):
    return "cyan" if arm == 4 else ("lime" if arm == 3 else "magenta")


def run_pair(key):
    a = main.read_image(ROOT / "train" / "images" / f"{key}_1.jpg")
    b = main.read_image(ROOT / "train" / "images" / f"{key}_2.jpg")
    frames = []
    for tag, img in (("image_1", a), ("image_2", b)):
        gray, mask = main.preprocess(img)
        vessels, skeleton = segment(gray, mask, "B20")
        xy, _ = main.extract(img, False)
        q = (xy + 0.5) / SCALE - 0.5
        overlay = step2_overlay(gray, vessels, skeleton)
        arms = [fe._arms(skeleton, int(round(x)), int(round(y))) for x, y in q]
        onskel = [bool(skeleton[int(round(y)), int(round(x))] > 0) for x, y in q]
        frames.append((tag, overlay, q, arms, onskel))
    return frames


def main_entry():
    (OUT / "zoom").mkdir(parents=True, exist_ok=True)
    for key in PAIRS:
        f1, f2 = run_pair(key)
        fig, axes = plt.subplots(1, 2, figsize=(18, 9))
        for ax, (tag, overlay, q, arms, onskel) in zip(axes, (f1, f2)):
            ax.imshow(overlay)
            for i, (x, y) in enumerate(q):
                ax.scatter(x, y, s=40, facecolors="none", edgecolors=color(arms[i]),
                           linewidths=1.5)
            nx = sum(1 for a in arms if a == 4)
            ny = sum(1 for a in arms if a == 3)
            no = len(q) - nx - ny
            ax.set_title(f"{tag}: {len(q)} pts (X={nx}, Y={ny}, multir={no})")
            ax.axis("off")
        ok = all(all(onskel) for _, _, _, _, onskel in (f1, f2))
        fig.suptitle(f"v21 all crossings on B20 skeleton | {key} | all-on-skeleton={ok}", fontsize=14)
        fig.tight_layout()
        fig.savefig(OUT / f"{key}_crossings.jpg", dpi=95)
        plt.close(fig)

        # 抽样放大：每张图前 12 个（按 quality 排序的交叉点）
        for img_col, (tag, overlay, q, arms, onskel) in enumerate((f1, f2)):
            k = min(12, len(q))
            fig2, axes2 = plt.subplots(3, 4, figsize=(10.4, 8.0))
            r = 140
            for i in range(k):
                r0, c0 = divmod(i, 4)
                ax = axes2[r0][c0]
                x, y = int(round(q[i][0])), int(round(q[i][1]))
                x0, x1 = max(0, x - r), min(1200, x + r)
                y0, y1 = max(0, y - r), min(1200, y + r)
                ax.imshow(overlay[y0:y1, x0:x1])
                ax.scatter(x - x0, y - y0, s=90, facecolors="none",
                           edgecolors=color(arms[i]), linewidths=2)
                ax.set_title(f"#{i + 1} arms={arms[i]}", fontsize=8)
                ax.axis("off")
            for ax in axes2.flat:
                ax.axis("off")
            fig2.suptitle(f"{key} {tag}: top-12 (by quality) zooms 280x280", fontsize=12)
            fig2.tight_layout()
            fig2.savefig(OUT / "zoom" / f"{key}_{img_col + 1}_top12.jpg", dpi=80)
            plt.close(fig2)
        print(key, "ok", ok, flush=True)


if __name__ == "__main__":
    main_entry()




