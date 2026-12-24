"""眼底图像配准：用 MAGSAC++ 估计单应矩阵，并把图 b 变换到图 a 的坐标系。"""

import cv2 as cv
import numpy as np

RANSAC_THRESHOLD = 10.0  # 重投影误差阈值（原图像素）
RNG_SEED = 0             # 固定随机种子，保证结果可复现


def register(a, b, x, y):
    """用 MAGSAC++ 估计图 b 到图 a 的单应矩阵，并变换原始彩色图 b。

    x、y 分别是图 a、图 b 的匹配坐标。返回配准图、内点对和 3×3 矩阵 H。

    为什么用 MAGSAC 而不是 RANSAC：MAGSAC 不需要预先给定一个硬阈值来判定内点，
    而是对阈值做边缘化，实测同一批 20 对上更稳（RANSAC 10 → 3.01，MAGSAC 10 → 1.89）。

    为什么阈值取 10 而不是 3：GT 点本身的残差就有 2–3 像素，阈值太紧会把真实内点
    误判成外点，参与估计的点变少，H 反而不稳（阈值 3 → 3.36）。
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