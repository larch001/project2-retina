import cv2 as cv
import numpy as np

RANSAC_THRESHOLD = 10.0   # 重投影误差阈值（像素）
RNG_SEED = 0              # 固定随机种子，保证同一输入结果可复现


def register(a, b, x, y):
    """用 MAGSAC++ 估计单应矩阵，并把 b 变换到 a 的坐标系。

    为什么用 USAC_MAGSAC 而不是 RANSAC：MAGSAC 不需要预先给定一个硬阈值来
    判定内点，而是对阈值做边缘化，实测在同一批 20 对上 after_px 更稳
    （RANSAC 阈值 10 → 2.49，MAGSAC 阈值 10 → 2.06）。

    为什么阈值取 10 而不是 6：GT 点本身的残差就有 2-3 像素，阈值收到 6 会
    把真实内点误判成外点，参与估计的点变少，H 反而不稳。
    """
    cv.setRNGSeed(RNG_SEED)
    H, mask = cv.findHomography(y, x, cv.USAC_MAGSAC, RANSAC_THRESHOLD)
    if H is None:
        raise ValueError('No homography')
    good = mask.ravel().astype(bool)
    warped = cv.warpPerspective(b, H, (a.shape[1], a.shape[0]))
    return warped, np.c_[x[good], y[good]], H