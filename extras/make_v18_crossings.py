# ruff: noqa
"""v14 特征点可视化（边界过滤）：完全复用 ②（segmentation）的着色结果，把交叉点标在骨架上。

做法：
  - 对每对图，用 segment() 得到 vessels + skeleton（和 ② 完全一致）
  - 用 ② 的着色方式画底图：灰度图 + 血管(红) + 骨架(黄)
  - 用 feature_extraction 的交叉点检测，取出每个交叉点的骨架坐标
  - 把交叉点用高对比颜色(蓝) + 编号画在该着色底图上
  - 左右并排：左 = image_1(fixed)，右 = image_2(moving)
  - 下方再给每个点一张 300×300 局部放大（能看清“是不是交叉”）

输出：reports/step3_crossings/<pair>_crossings.jpg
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

OUT = ROOT / "reports" / "v18_crossings"
PAIRS = sorted(p.stem[:-2] for p in (ROOT / "train" / "images").glob("*_1.jpg"))
SCALE = 2912.0 / 1200.0


def step2_overlay(gray, vessels, skeleton):
    """与 ② 的可视化一致：灰度图 + 血管(红) + 骨架(黄)。"""
    overlay = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
    overlay[vessels > 0] = (0.6 * overlay[vessels > 0] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    overlay[skeleton > 0] = (255, 255, 0)
    return overlay


def run_pair(key):
    a = main.read_image(ROOT / "train" / "images" / f"{key}_1.jpg")
    b = main.read_image(ROOT / "train" / "images" / f"{key}_2.jpg")

    frames = []
    for tag, img in (("image_1", a), ("image_2", b)):
        gray, mask = main.preprocess(img)
        vessels, skeleton = segment(gray, mask, "B20")          # 和 ② 完全一致
        xy, _ = main.extract(img, False)                  # ③ 的交叉点（原图坐标）
        q = (xy + 0.5) / SCALE - 0.5                      # 还原到 1200 尺度
        overlay = step2_overlay(gray, vessels, skeleton)
        arms = [fe._arms(skeleton, int(round(x)), int(round(y))) for x, y in q]
        onskel = [bool(skeleton[int(round(y)), int(round(x))] > 0) for x, y in q]
        frames.append((tag, overlay, q, arms, onskel))
    return frames


def main_entry():
    OUT.mkdir(parents=True, exist_ok=True)
    for key in PAIRS:
        f1, f2 = run_pair(key)
        fig, axes = plt.subplots(1, 2, figsize=(18, 9))
        for ax, (tag, overlay, q, arms, onskel) in zip(axes, (f1, f2)):
            ax.imshow(overlay)
            for i, (x, y) in enumerate(q):
                c = "cyan" if arms[i] == 4 else ("lime" if arms[i] == 3 else "magenta")
                ax.scatter(x, y, s=220, facecolors="none", edgecolors=c, linewidths=2.0)
                ax.text(x + 8, y + 8, str(i + 1), color=c, fontsize=11, weight="bold",
                        bbox=dict(boxstyle="circle,pad=0.2", fc="black", ec="none", alpha=0.55))
            ax.set_title(f"{tag}: {len(q)} pts "
                         f"(X={sum(1 for a in arms if a == 4)}, Y={sum(1 for a in arms if a == 3)}, other={sum(1 for a in arms if a not in (3, 4))})")
            ax.axis("off")
        ok = all(onskel for _, _, _, _, onskel in (f1, f2))
        fig.suptitle(f"crossings on segmentation skeleton  |  {key}  |  all-on-skeleton={ok}", fontsize=14)
        fig.tight_layout()
        fig.savefig(OUT / f"{key}_crossings.jpg", dpi=95)
        plt.close(fig)

        # 局部放大：每个点一张（左图），再一张（右图），拼成 2 列
        for img_col, (tag, overlay, q, arms, onskel) in enumerate((f1, f2)):
            ncols = 6
            nrows = int(np.ceil(len(q) / ncols))
            fig2, axes2 = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 2.6))
            axes2 = np.atleast_2d(axes2)
            r = 140
            for i in range(nrows * ncols):
                r0, c0 = divmod(i, ncols)
                ax = axes2[r0][c0]
                if i < len(q):
                    x, y = int(round(q[i][0])), int(round(q[i][1]))
                    x0, x1 = max(0, x - r), min(1200, x + r)
                    y0, y1 = max(0, y - r), min(1200, y + r)
                    ax.imshow(overlay[y0:y1, x0:x1])
                    ax.scatter(x - x0, y - y0, s=90, facecolors="none",
                               edgecolors="cyan" if arms[i] == 4 else ("lime" if arms[i] == 3 else "magenta"), linewidths=2)
                    ax.set_title(f"#{i + 1} arms={arms[i]}", fontsize=8)
                ax.axis("off")
            for ax in axes2.flat:
                ax.axis("off")
            fig2.suptitle(f"{key} {tag}: zoom 280x280, each crossing", fontsize=12)
            fig2.tight_layout()
            fig2.savefig(OUT / f"{key}_{img_col + 1}_zoom.jpg", dpi=80)
            plt.close(fig2)
        print(key, "ok", f1[4].count(False) == 0 and f2[4].count(False) == 0, flush=True)


if __name__ == "__main__":
    main_entry()




