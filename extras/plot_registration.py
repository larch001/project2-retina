"""配准结果可视化（模块 ⑤ 的辅助工具，不属于提交物）。

    uv run python extras/plot_registration.py S08
    uv run python extras/plot_registration.py all          # 20 对逐张出图

输出：reports/registration_<key>.png

说明：本文件会读取 train/points 下的人工控制点，只用于在图上标注和算出误差数字。
提交物 demo/registration.py 里**不允许**读这些文件，所以这段代码放在 extras/。
"""

import sys
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))

from main import read_image  # noqa: E402
from matching import match  # noqa: E402
from registration import register  # noqa: E402

OUT = ROOT / "reports"
PANELS = ("参考原图", "待配准原图", "参考图血管掩膜", "待配准图血管掩膜", "配准前", "配准后")


def _extract(image):
    """复用预处理、分割、特征提取，保留血管掩膜用于绘图。"""
    from feature_extraction import features_with_skeleton
    from preprocessing import preprocess
    from segmentation import segment

    gray, fov = preprocess(image)
    vessels, skeleton = segment(gray, fov)
    xy, desc = features_with_skeleton(gray, fov, image.shape, skeleton)
    return vessels, xy, desc


def plot_pair(fixed_path, moving_path, manual_path=None):
    fixed = read_image(fixed_path)
    moving = read_image(moving_path)
    fixed_mask, fixed_xy, fixed_desc = _extract(fixed)
    moving_mask, moving_xy, moving_desc = _extract(moving)
    x, y = match(fixed_xy, fixed_desc, moving_xy, moving_desc)
    warped, inliers, H = register(fixed, moving, x, y)

    manual = None
    if manual_path is not None and Path(manual_path).is_file():
        manual = np.loadtxt(manual_path, ndmin=2)

    panels = [(fixed, PANELS[0]), (moving, PANELS[1]),
              (fixed_mask, PANELS[2]), (moving_mask, PANELS[3]),
              (moving, PANELS[4]), (warped, PANELS[5])]
    key = Path(fixed_path).stem.removesuffix("_1")
    caption = f"白点为全部 {len(x)} 对匹配，{len(inliers)} 对通过几何检验"

    fonts = font_manager.get_font_names()
    font = next((n for n in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC") if n in fonts), "sans-serif")
    fig, axes = plt.subplots(3, 2, figsize=(6.2, 9.2), layout="constrained")
    for ax, (image, label) in zip(axes.flat, panels):
        if image.ndim == 2:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        ax.set_title(label, fontsize=11, fontfamily=font)
        ax.axis("off")

    for col, matched in enumerate((x, y)):
        ax = axes[0, col]
        ax.scatter(matched[:, 0], matched[:, 1], s=3, c="white", alpha=0.8, linewidths=0)
        if manual is not None:
            points = manual[:, 2 * col:2 * col + 2]
            ax.scatter(points[:, 0], points[:, 1], s=40, facecolors="none", edgecolors="#ffe04b")
            for number, point in enumerate(points, 1):
                ax.annotate(str(number), point, xytext=(5, 3), textcoords="offset points",
                            color="#ffe04b", fontsize=8, weight="bold")

    if manual is not None:
        target, source = manual[:, :2], manual[:, 2:]
        mapped = cv.perspectiveTransform(source[:, None, :].copy(), H)[:, 0]
        before = np.linalg.norm(source - target, axis=1).mean()
        after = np.linalg.norm(mapped - target, axis=1).mean()
        caption += f"\n黄圈为 {len(manual)} 对人工点，平均误差 {before:.2f} → {after:.2f} px"

    fig.suptitle(f"{key}  眼底图像配准\n{caption}", fontsize=11, fontfamily=font)
    return fig, key


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description="绘制眼底图像配准对比图")
    parser.add_argument("pair", nargs="?", default="S08", help="图像对编号，或 all")
    args = parser.parse_args()

    images = ROOT / "train" / "images"
    pattern = "*_1.*" if args.pair.lower() == "all" else f"{args.pair}_1.*"
    fixed_paths = sorted(images.glob(pattern))
    if not fixed_paths:
        parser.error(f"找不到图像对 {args.pair}")

    OUT.mkdir(exist_ok=True)
    for fixed_path in fixed_paths:
        key = fixed_path.stem.removesuffix("_1")
        moving_path = next(images.glob(f"{key}_2.*"), None)
        if moving_path is None:
            print(f"跳过 {key}：缺少第二张图")
            continue
        manual_path = ROOT / "train" / "points" / f"control_points_{key}.txt"
        fig, key = plot_pair(fixed_path, moving_path, manual_path)
        target = OUT / f"registration_{key}.png"
        fig.savefig(target, dpi=120)
        plt.close(fig)
        print(f"写入 {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()