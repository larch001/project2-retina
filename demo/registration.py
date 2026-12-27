"""将移动眼底图 b 配准到固定图 a，先估计单应变换，再优化局部位移。"""

import cv2 as cv
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import map_coordinates
from scipy.optimize import root

if __package__:
    from .preprocessing import WORK_SIZE, _field_of_view
else:
    from preprocessing import WORK_SIZE, _field_of_view

RANSAC_THRESHOLD = 10.0
RNG_SEED = 0
DEMONS_FACTOR = 3
DEMONS_STEPS = 40
DEMONS_SIGMA = 2.0


def _green(image):
    return image if image.ndim == 2 else image[:, :, 1]


def _fov(image):
    small = cv.resize(_green(image), WORK_SIZE, interpolation=cv.INTER_AREA)
    return cv.resize(_field_of_view(small), image.shape[1::-1], interpolation=cv.INTER_NEAREST)


def _refine(a, b, aligned, H):
    h, w = a.shape[:2]
    moving = cv.warpPerspective(_fov(b), H, (w, h), flags=cv.INTER_NEAREST)
    fov = cv.erode(_fov(a) & moving, np.ones((7, 7), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
    if not fov.any():
        raise ValueError("无有效重叠视场")
    depth = cv.distanceTransform(fov.astype(np.uint8), cv.DIST_L2, 5)
    weight = np.clip((depth - 12) / 48, 0, 1)
    size = (max(1, w // DEMONS_FACTOR), max(1, h // DEMONS_FACTOR))

    def signal(image):
        green = _green(image).astype(np.float32)
        detail = (cv.GaussianBlur(green, (0, 0), 1.5) - cv.GaussianBlur(green, (0, 0), 12)) * weight
        return sitk.GetImageFromArray(cv.resize(detail, size, interpolation=cv.INTER_AREA))

    solver = sitk.DiffeomorphicDemonsRegistrationFilter()
    solver.SetUseFirstOrderExp(False)
    solver.SetMaximumUpdateStepLength(0.5)
    solver.SetNumberOfIterations(DEMONS_STEPS)
    solver.SetStandardDeviations(DEMONS_SIGMA)
    solver.SetMaximumRMSError(0.001)
    u = solver.Execute(signal(a), signal(aligned))
    field = cv.resize(sitk.GetArrayFromImage(u).astype(np.float32), (w, h))
    field *= np.float32([w / size[0], h / size[1]])
    field *= weight[:, :, None]
    if not np.isfinite(field).all():
        raise ValueError("局部位移场存在无效数值")

    # p 是目标图坐标，p + u(p) 位于全局配准图，逆变换后得到原始图 b 的采样点。
    lookup = field.copy()
    lookup[:, :, 0] += np.arange(w, dtype=np.float32)
    lookup[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
    source = cv.perspectiveTransform(lookup, np.linalg.inv(H))
    warped = cv.remap(b, source, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
    return warped, field


def forward_points(xy, H, field):
    """将移动图 N×2 原像素坐标映射到固定图。求解 p + u(p) = H(q)。"""
    xy = np.ascontiguousarray(xy, dtype=np.float64).reshape(-1, 1, 2)
    if not len(xy):
        return xy.reshape(0, 2)
    aligned = cv.perspectiveTransform(xy, H)[:, 0]
    points = []
    for q in aligned:

        def residual(p):
            u = [map_coordinates(field[:, :, j], p[::-1, None], order=1, mode="nearest")[0] for j in (0, 1)]
            return p + u - q

        point = root(residual, q, options={"eps": 1e-7}).x
        if not np.isfinite(point).all() or np.linalg.norm(residual(point)) > 0.01:
            raise ValueError("点坐标反解残差超过 0.01 px")
        points.append(point)
    return np.asarray(points)


def register_with_field(a, b, x, y):
    """返回最终图、全局内点、全局 H 和固定图网格上的反向局部位移 (dx,dy)。"""
    if len(x) != len(y) or len(x) < 4:
        raise ValueError("估计单应矩阵至少需要 4 对匹配点")

    cv.setRNGSeed(RNG_SEED)
    H, mask = cv.findHomography(
        srcPoints=y,
        dstPoints=x,
        method=cv.USAC_MAGSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
    )
    if H is None or mask is None or not np.isfinite(H).all() or np.count_nonzero(mask) < 4:
        raise ValueError("配准失败，无法估计有效的单应矩阵")

    height, width = a.shape[:2]
    registered = cv.warpPerspective(b, H, (width, height))
    is_inlier = mask.ravel().astype(bool)
    inliers = np.column_stack((x[is_inlier], y[is_inlier]))
    warped, field = _refine(a, b, registered, H)
    return warped, inliers, H, field


def register(a, b, x, y):
    """兼容主程序。H 仅描述全局步骤，完整点映射请使用 register_with_field 和 forward_points。"""
    warped, inliers, H, _ = register_with_field(a, b, x, y)
    return warped, inliers, H
