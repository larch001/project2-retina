import cv2 as cv
import numpy as np

SCORE_MIN = 0.65
SIMILARITY_BLOCK_ROWS = 256
ANCHOR_TOP = 200
MIN_AFFINE_ANCHORS = 12
AFFINE_FIT_TOLERANCE = 30.0  # 拟合时判定锚点内点的距离（原图像素）
AFFINE_FILTER_TOLERANCE = 100.0  # 给粗模型与最终单应变换的差异留余量
TRANSLATION_TOLERANCE = 300.0
LOCAL_ANCHOR_TOLERANCE = 35.0
LOCAL_OVERLAP_FRACTION = 0.25  # 以锚点坐标的四分位距为单位
MIN_LOCAL_ANCHORS = 20
LOCAL_FIT_TOLERANCE = 10.0
LOCAL_FILTER_TOLERANCE = 12.0
MIN_LOCAL_GAIN = 0.7  # 锚点第 90 百分位重投影误差的下降量（像素）
MATCH_BUDGET = 600
GEOMETRY_WEIGHT = 0.02


def _fit_affine(fixed, moving, anchors, tolerance):
    cv.setRNGSeed(0)
    affine, support = cv.estimateAffine2D(
        moving[anchors], fixed[anchors], method=cv.RANSAC,
        ransacReprojThreshold=tolerance,
    )
    if affine is None or support is None or not np.isfinite(affine).all():
        return None
    if np.count_nonzero(support) * 2 < len(anchors):
        return None
    return affine


def _reprojection_error(fixed, moving, affine):
    projected = cv.transform(moving[:, None, :], affine)[:, 0]
    return np.linalg.norm(fixed - projected, axis=1)


def _refine_candidates(fixed, moving, scores, order, global_error, keep):
    """拟合四个重叠区域，按局部模型提供的约束筛选候选。"""
    reliable = global_error < AFFINE_FIT_TOLERANCE
    if np.count_nonzero(reliable) < MIN_LOCAL_ANCHORS:
        return keep
    center = np.median(moving[reliable], axis=0)
    lower, upper = np.quantile(moving[reliable], [0.25, 0.75], axis=0)
    overlap = LOCAL_OVERLAP_FRACTION * (upper - lower)
    region = (moving >= center) * 2 - 1
    local_error = global_error.copy()
    modeled = np.zeros(len(fixed), dtype=bool)

    for direction in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        tile = (region == direction).all(axis=1)
        if not np.any(tile):
            continue
        nearby = ((moving - center) * direction > -overlap).all(axis=1)
        eligible = nearby & (global_error < LOCAL_ANCHOR_TOLERANCE)
        anchors = order[eligible[order]][:ANCHOR_TOP]
        if len(anchors) < MIN_LOCAL_ANCHORS:
            continue
        affine = _fit_affine(fixed, moving, anchors, LOCAL_FIT_TOLERANCE)
        if affine is not None:
            local_error[tile] = _reprojection_error(fixed[tile], moving[tile], affine)
            modeled[tile] = True

    check = reliable & modeled
    if np.count_nonzero(check) < MIN_LOCAL_ANCHORS:
        return keep
    global_p90 = np.quantile(global_error[check], 0.9)
    local_p90 = np.quantile(local_error[check], 0.9)
    if global_p90 - local_p90 >= MIN_LOCAL_GAIN:
        # 局部一致的匹配可以保留，锚点不足的区域仍由全局模型约束。
        refined = keep & ((local_error < LOCAL_FILTER_TOLERANCE) | ~modeled)
        return refined if np.count_nonzero(refined) >= 4 else keep

    # 局部模型优势不明显时，用外观与几何的综合分减少冗余候选。
    candidates = np.flatnonzero(keep)
    if len(candidates) <= MATCH_BUDGET:
        return keep
    error = np.minimum(global_error[candidates], local_error[candidates])
    quality = scores[candidates] - GEOMETRY_WEIGHT * (error / LOCAL_FIT_TOLERANCE) ** 2
    best = candidates[np.argsort(-quality, kind='stable')[:MATCH_BUDGET]]
    refined = np.zeros(len(fixed), dtype=bool)
    refined[best] = True
    return refined


def _spatial_mask(fixed, moving, scores):
    """先用全局粗仿射筛选，锚点支持不足时退回平移筛选。"""
    if np.array_equal(fixed, moving):
        return np.ones(len(fixed), dtype=bool)
    order = np.argsort(-scores) if len(fixed) > ANCHOR_TOP else np.arange(len(fixed))
    anchors = order[:ANCHOR_TOP]
    if len(anchors) >= MIN_AFFINE_ANCHORS:
        affine = _fit_affine(fixed, moving, anchors, AFFINE_FIT_TOLERANCE)
        if affine is not None:
            global_error = _reprojection_error(fixed, moving, affine)
            keep = global_error < AFFINE_FILTER_TOLERANCE
            if np.count_nonzero(keep) >= 4:
                return _refine_candidates(fixed, moving, scores, order, global_error, keep)

    shift = fixed - moving
    typical_shift = np.median(shift[anchors], axis=0)
    return np.linalg.norm(shift - typical_shift, axis=1) < TRANSLATION_TOLERANCE


def _mutual_candidates(d, e):
    """分块搜索双向最佳候选，并保留 argmax 优先选较小下标的规则。"""
    d, e = np.ascontiguousarray(d), np.ascontiguousarray(e)
    moving_for_fixed = np.empty(len(d), dtype=np.intp)
    fixed_scores = np.empty(len(d), dtype=d.dtype)
    fixed_for_moving = np.zeros(len(e), dtype=np.intp)
    moving_scores = np.full(len(e), -np.inf, dtype=d.dtype)
    moving_indices = np.arange(len(e))

    for start in range(0, len(d), SIMILARITY_BLOCK_ROWS):
        stop = min(start + SIMILARITY_BLOCK_ROWS, len(d))
        corr = cv.gemm(d[start:stop], e, 1, None, 0, flags=cv.GEMM_2_T)
        best_moving = corr.argmax(axis=1)
        moving_for_fixed[start:stop] = best_moving
        fixed_scores[start:stop] = corr[np.arange(stop - start), best_moving]

        best_fixed = corr.argmax(axis=0)
        block_scores = corr[best_fixed, moving_indices]
        improved = block_scores > moving_scores
        fixed_for_moving[improved] = start + best_fixed[improved]
        moving_scores[improved] = block_scores[improved]

    fixed_indices = np.arange(len(d))
    keep = (fixed_for_moving[moving_for_fixed] == fixed_indices) & (fixed_scores > SCORE_MIN)
    return fixed_indices[keep], moving_for_fixed[keep], fixed_scores[keep]


def match(x, d, y, e):
    """用双向余弦最近邻和几何预筛寻找一一对应的点。"""
    if min(len(x), len(y)) < 4:
        raise ValueError('Too few matches')
    idx_i, idx_j, scores = _mutual_candidates(d, e)
    if len(idx_i) < 4:
        raise ValueError('Too few matches')

    ok = _spatial_mask(x[idx_i], y[idx_j], scores)
    idx_i, idx_j = idx_i[ok], idx_j[ok]
    if len(idx_i) < 4:
        raise ValueError('Too few matches')
    return x[idx_i], y[idx_j]
