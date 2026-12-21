"""眼底图像配准。直接运行时绘制配准前后的对比图。"""

from pathlib import Path

import cv2 as cv
import numpy as np

RANSAC_THRESHOLD = 10.0  # 原图像素
RNG_SEED = 0


def register(a, b, x, y):
    """用 MAGSAC++ 估计图 b 到图 a 的单应矩阵，并变换原始彩色图 b。

    x、y 分别是图 a、图 b 的匹配坐标。返回配准图、内点对和 3×3 矩阵 H。
    """
    if len(x) != len(y) or len(x) < 4:
        raise ValueError('估计单应矩阵至少需要 4 对匹配点')

    cv.setRNGSeed(RNG_SEED)
    H, mask = cv.findHomography(
        srcPoints=y,
        dstPoints=x,
        method=cv.USAC_MAGSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
    )
    if H is None or mask is None or not np.isfinite(H).all() or np.count_nonzero(mask) < 4:
        raise ValueError('配准失败，无法估计有效的单应矩阵')

    height, width = a.shape[:2]
    registered = cv.warpPerspective(b, H, (width, height))
    is_inlier = mask.ravel().astype(bool)
    inliers = np.column_stack((x[is_inlier], y[is_inlier]))
    return registered, inliers, H


def _extract(image):
    """复用小组的预处理、分割和特征提取，保留血管掩膜用于绘图。"""
    from feature_extraction import features_with_skeleton
    from preprocessing import preprocess
    from segmentation import segment

    gray, fov = preprocess(image)
    vessels, skeleton = segment(gray, fov)
    xy, desc = features_with_skeleton(gray, fov, image.shape, skeleton)
    return vessels, xy, desc


def plot_pair(fixed_path, moving_path, manual_path=None):
    """画出一对图像的 3×2 配准对比图，并返回 Matplotlib Figure。"""
    import matplotlib.pyplot as plt
    from main import read_image
    from matching import match
    from matplotlib import font_manager

    fixed = read_image(fixed_path)
    moving = read_image(moving_path)
    fixed_mask, fixed_xy, fixed_desc = _extract(fixed)
    moving_mask, moving_xy, moving_desc = _extract(moving)
    x, y = match(fixed_xy, fixed_desc, moving_xy, moving_desc)
    warped, inliers, H = register(fixed, moving, x, y)

    # 拟合完成后才读取人工点，用于画图和测量误差。
    manual = None
    if manual_path is not None and Path(manual_path).is_file():
        manual = np.loadtxt(manual_path, ndmin=2)

    panels = [
        (fixed, '参考原图'), (moving, '待配准原图'),
        (fixed_mask, '参考图血管掩膜'), (moving_mask, '待配准图血管掩膜'),
        (moving, '配准前'), (warped, '配准后'),
    ]
    key = Path(fixed_path).stem.removesuffix('_1')
    caption = f'白点为全部 {len(x)} 对匹配，{len(inliers)} 对通过几何检验'

    available_fonts = font_manager.get_font_names()
    font = next((name for name in ('Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC')
                 if name in available_fonts), 'sans-serif')
    fig, axes = plt.subplots(3, 2, figsize=(6.2, 9.2), layout='constrained')
    for ax, (image, label) in zip(axes.flat, panels):
        if image.ndim == 2:
            ax.imshow(image, cmap='gray', vmin=0, vmax=255)
        else:
            ax.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        ax.set_title(label, fontsize=11, fontfamily=font)
        ax.axis('off')

    for col, matched in enumerate((x, y)):
        ax = axes[0, col]
        ax.scatter(matched[:, 0], matched[:, 1], s=3, c='white', alpha=0.8, linewidths=0)
        if manual is not None:
            xy = manual[:, 2 * col:2 * col + 2]
            ax.scatter(xy[:, 0], xy[:, 1], s=40, facecolors='none', edgecolors='#ffe04b')
            for number, point in enumerate(xy, 1):
                ax.annotate(str(number), point, xytext=(5, 3), textcoords='offset points',
                            color='#ffe04b', fontsize=8, weight='bold')

    if manual is not None:
        target, source = manual[:, :2], manual[:, 2:]
        mapped = cv.perspectiveTransform(source[:, None, :].copy(), H)[:, 0]
        before = np.linalg.norm(source - target, axis=1).mean()
        after = np.linalg.norm(mapped - target, axis=1).mean()
        caption += f'\n黄圈为 {len(manual)} 对人工点，平均误差 {before:.2f} → {after:.2f} px'

    fig.suptitle(f'{key}  眼底图像配准\n{caption}', fontsize=11, fontfamily=font)
    return fig


def _main():
    from argparse import ArgumentParser

    import matplotlib.pyplot as plt

    parser = ArgumentParser(description='绘制眼底图像配准对比图')
    parser.add_argument('pair', nargs='?', default='S08', help='图像对编号，输入 all 逐对查看')
    args = parser.parse_args()

    demo = Path(__file__).resolve().parent
    train = demo.parent / 'train'
    pattern = '*_1.*' if args.pair == 'all' else f'{args.pair}_1.*'
    folder = train / 'images'
    fixed_paths = sorted(folder.glob(pattern))
    if not fixed_paths:
        folder = demo / 'images'
        fixed_paths = sorted(folder.glob(pattern))
    if not fixed_paths:
        parser.error(f'找不到图像对 {args.pair}')

    for fixed_path in fixed_paths:
        key = fixed_path.stem.removesuffix('_1')
        moving_path = next(folder.glob(f'{key}_2.*'), None)
        if moving_path is None:
            print(f'跳过 {key}，缺少第 2 张图像')
            continue
        manual_path = train / 'points' / f'control_points_{key}.txt' if folder == train / 'images' else None
        fig = plot_pair(fixed_path, moving_path, manual_path)
        plt.show()
        plt.close(fig)


if __name__ == '__main__':
    _main()
