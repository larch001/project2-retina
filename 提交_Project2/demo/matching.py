"""④ 与主线相同的粗匹配，按需用 C 版原图精修、双向复核与补点。

仅返回配对坐标。第五步仍由 registration.register 估计 H 并变换图像。
与 extras/d_matching_c.py 的 observations 和 consensus_order 保持一致。
"""
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

if __package__:
    from .preprocessing import WORK_SIZE, _field_of_view
    from .registration import RANSAC_THRESHOLD, RNG_SEED
else:
    from preprocessing import WORK_SIZE, _field_of_view
    from registration import RANSAC_THRESHOLD, RNG_SEED

W = 2912  # C 版图块和补点参数以课程原图尺寸标定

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


def match(x, d, y, e, *, images=None):
    """保持四参数调用的粗匹配行为，提供课程原图时接入 C 版精修与补点。"""
    if min(len(x), len(y)) < 4:
        raise ValueError('Too few matches')
    idx_i, idx_j, scores = _mutual_candidates(d, e)
    if len(idx_i) < 4:
        raise ValueError('Too few matches')

    ok = _spatial_mask(x[idx_i], y[idx_j], scores)
    idx_i, idx_j = idx_i[ok], idx_j[ok]
    if len(idx_i) < 4:
        raise ValueError('Too few matches')
    fixed, moving = x[idx_i], y[idx_j]
    if images is None or np.array_equal(fixed, moving):
        return fixed, moving

    a, b = images
    if a.shape != (W, W, 3) or b.shape != (W, W, 3):
        return fixed, moving
    return _refine_with_images(a, b, fixed, moving)


def norm(d):
    return np.linalg.norm(d, axis=1)


def proj(h, xy):
    return cv.perspectiveTransform(np.ascontiguousarray(xy[:, None, :], dtype="float64"), h)[:, 0]


def estimate(x, y):
    """与团队⑤使用相同的 MAGSAC++ 配置，方向为移动图 y 到固定图 x。"""
    if len(x) < 4:
        raise ValueError("匹配不足四对")
    cv.setRNGSeed(RNG_SEED)
    h, mask = cv.findHomography(y, x, cv.USAC_MAGSAC, RANSAC_THRESHOLD)
    if h is None or mask is None or mask.sum() < 4 or not np.isfinite(h).all():
        raise ValueError("单应矩阵无效")
    return h, mask.ravel() > 0


def _orders(x, y):
    """同一批点对采用固定的几何排序。平局时以四列原始坐标决定先后。"""
    a, b = x.astype(np.float64).T
    c, d = y.astype(np.float64).T
    for coordinate in (a, b, a + b, a - b):
        order = np.lexsort((d, c, b, a, coordinate))
        yield order
        yield order[::-1]
    radius2 = (a - np.median(a)) ** 2 + (b - np.median(b)) ** 2
    yield np.lexsort((d, c, b, a, radius2))


def consensus_order(x, y):
    """保持匹配关系。选出在 7×7 探针上与其余预测分歧较小的点序。"""
    if np.array_equal(x, y):
        return np.arange(len(x))
    low, high = np.quantile(y, [0.05, 0.95], axis=0)
    probes = np.array(np.meshgrid(*np.linspace(low, high, 7).T)).reshape(2, -1).T
    orders, mapped = [], []
    for ids in _orders(x, y):
        try:
            h, _ = estimate(x[ids], y[ids])
        except ValueError:
            continue
        coords = proj(h, probes)
        if np.isfinite(coords).all():
            orders.append(ids)
            mapped.append(coords)
    if not mapped:
        return np.arange(len(x))
    v = np.asarray(mapped)
    distances = np.median(np.linalg.norm(v[:, None] - v[None, :], axis=-1), axis=-1)
    score = np.median(distances, axis=1) + 0.001 * np.mean(np.minimum(distances, 20), axis=1)
    return orders[int(np.argmin(score))]


def sorted_estimate(x, y):
    order = consensus_order(x, y)
    return estimate(x[order], y[order])[0]


# 原图精修。两侧的初值必须是实际匹配点，不输入人工坐标或合成变换。
def refine_pairs(a, b, x, y, h):
    """h 为移动图到固定图的粗单应矩阵。输出仍按输入行序排列，均为原图像素。"""
    x, y = [np.ascontiguousarray(p, dtype=np.float32).reshape(-1, 2) for p in (x, y)]
    if len(x) != len(y):
        raise ValueError("两端坐标行数不同")
    n = len(x)
    # x 固定。失败时 y 保持原值，跟踪失败但相关搜索成功时沿用亚像素结果。
    target = y.copy()
    scores = np.zeros(n, np.float32)
    accepted = np.zeros(n, bool)
    green_a, green_b = [np.ascontiguousarray(im[:, :, 1]) for im in (a, b)]
    H = np.asarray(h, np.float64) if h is not None else np.eye(3)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        H = np.eye(3)

    # 在移动端 y 对 H 求导，逆雅可比 J 把固定图中的小位移转为移动图位移。
    # 每个窗口中心仍在原始观测点上，H 不决定两幅图中心应相距多远。
    def patch_matrix(q):
        z = H[:, :2] @ q + H[:, 2]
        if abs(z[2]) > 1e-10:
            D = (H[:2, :2] - np.outer(z[:2] / z[2], H[2, :2])) / z[2]
            if np.isfinite(D).all():
                s = np.linalg.svd(D, compute_uv=False)
                if s[-1] >= 0.55 and s[0] <= 1.8 and np.linalg.det(D) > 0:
                    return np.linalg.inv(D)
        return np.eye(2)

    C, R, W = 56, 14, 23  # 113×113 图块，±14 px 搜索，47×47 对照窗
    c = np.array([C, C], np.float32)
    center = slice(C - W, C + W + 1)
    region = slice(C - W - R, C + W + R + 1)
    iy, ix = np.mgrid[-R : R + 1, -R : R + 1]

    def inside(p, g, margin):
        return margin <= p[0] < g.shape[1] - margin and margin <= p[1] < g.shape[0] - margin

    def patch(g, p, J):
        # 从原图一步插值得到方向一致的图块，跳过越界窗口，不用黑边填充匹配。
        M = np.column_stack((J, p - J @ c))
        u = cv.warpAffine(g, M, (2 * C + 1, 2 * C + 1), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP).astype(
            np.float32
        )
        # 消除缓慢光照变化，抑制 JPEG 噪声，归一化给要求 8 位输入的 LK。
        z = cv.GaussianBlur(u, (0, 0), 1.15) - cv.GaussianBlur(u, (0, 0), 8.0)
        z = z - z[region, region].mean()
        scale = float(z[region, region].std())
        if scale < 0.65 or float(z[center, center].std()) < 0.55:
            return None
        return np.clip(np.rint(128 + z * (32.0 / scale)), 0, 255).astype(np.uint8)

    def search(A, B):
        # 中心模板在对侧搜索，边界峰不能可靠拟合，直接标为失败。
        v = cv.matchTemplate(B[region, region], A[center, center], cv.TM_CCOEFF_NORMED)
        _, peak, _, (u, t) = cv.minMaxLoc(v)
        if not np.isfinite(peak) or peak < 0.30 or min(u, t) == 0 or max(u, t) == 2 * R:
            return None
        d0 = np.array([u - R, t - R], np.float32)
        other = float(v[(ix - d0[0]) ** 2 + (iy - d0[1]) ** 2 >= 5**2].max())
        gap = max(peak - other, 0.0)
        # 3×3 邻域拟合含交叉项的二次曲面。退化或峰值越界则保留整数偏移。
        p = v[t - 1 : t + 2, u - 1 : u + 2].astype(np.float64)
        g = 0.5 * np.array([p[1, 2] - p[1, 0], p[2, 1] - p[0, 1]])
        xx = p[1, 2] + p[1, 0] - 2 * p[1, 1]
        yy = p[2, 1] + p[0, 1] - 2 * p[1, 1]
        xy = 0.25 * (p[2, 2] - p[2, 0] - p[0, 2] + p[0, 0])
        d = d0.copy()
        if xx < 0 and xx * yy - xy * xy > 1e-8:
            offset = np.linalg.solve([[xx, xy], [xy, yy]], -g)
            if np.max(np.abs(offset)) <= 1.0:
                d += offset.astype(np.float32)
        strength = np.clip((peak - 0.30) / 0.65, 0.0, 1.0)
        confidence = float(strength * (0.65 + 0.35 * np.clip(gap / 0.12, 0.0, 1.0)))
        return d0, d, peak, gap, confidence

    def track(A, B, start, guess=None):
        p = np.float32(start).reshape(1, 1, 2)
        q = None if guess is None else np.float32(guess).reshape(1, 1, 2).copy()
        try:
            pos, ok, _ = cv.calcOpticalFlowPyrLK(
                A,
                B,
                p,
                q,
                winSize=(35, 35),
                maxLevel=1,
                criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 25, 0.01),
                flags=0 if guess is None else cv.OPTFLOW_USE_INITIAL_FLOW,
                minEigThreshold=1e-4,
            )
        except cv.error:
            return None
        if pos is None or ok is None or not ok[0, 0] or not np.isfinite(pos).all():
            return None
        return pos[0, 0]

    for i, (p, q) in enumerate(zip(x, y)):
        J = patch_matrix(q)
        if not inside(p, green_a, C + 2) or not inside(q, green_b, C * np.max(np.sum(np.abs(J), axis=1)) + 2):
            continue
        A, B = patch(green_a, p, np.eye(2)), patch(green_b, q, J)
        if A is None or B is None:
            continue
        fwd = search(A, B)
        if fwd is None:
            continue
        _, d, peak, gap, quality = fwd
        target[i] = q + J @ d
        # LK 以相关峰为起点，只允许再小幅调整，避免沿直血管漂移。
        tip = track(A, B, c, c + d)
        if tip is None or np.max(np.abs(tip - c)) > R or np.linalg.norm(tip - c - d) > 2.5:
            continue
        target[i] = q + J @ (tip - c)
        # 从实际追踪到的位置反向跟踪，不提供返回目标；再用独立反向模板查歧义。
        back = track(B, A, tip)
        rev = search(B, A)
        if back is None or rev is None:
            continue
        cycle = float(np.linalg.norm(back - c))
        opposite = float(np.linalg.norm(tip - c + rev[1]))
        scores[i] = np.sqrt(quality * rev[4]) * np.exp(-0.5 * ((cycle / 1.25) ** 2 + (opposite / 3.0) ** 2))
        accepted[i] = (
            cycle <= 1.25 and opposite <= 3.0 and min(peak, rev[2]) >= 0.48 and min(gap, rev[3]) >= 0.015
        )

    # 有冲突的行恢复为原匹配，并继续检查恢复后出现的新冲突。
    while n:
        _, labels, count = np.unique(np.round(target, 3), axis=0, return_inverse=True, return_counts=True)
        conflict = (count[labels.ravel()] > 1) & np.any(target != y, axis=1)
        if not conflict.any():
            break
        target[conflict] = y[conflict]
        scores[conflict] = 0.0
        accepted[conflict] = False
    return x.copy(), target, accepted, scores


def extra_observations(a, b, mask_a, mask_b, prior, H, limit=320):
    # 在 1200 绿色图的结构张量响应图中补候选。同一格最多两处，保留空格。
    small_a = cv.resize(a[:, :, 1], (1200, 1200), interpolation=cv.INTER_AREA)
    g = cv.createCLAHE(clipLimit=2.0, tileGridSize=(12, 12)).apply(small_a)
    g = cv.GaussianBlur(g, (5, 5), 1.0)
    val = cv.cornerMinEigenVal(g, blockSize=7, ksize=3)
    margin = cv.distanceTransform(mask_a, cv.DIST_L2, 5) > 36
    if not margin.any():
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32), np.empty(0)
    valid = (val == cv.dilate(val, np.ones((17, 17), "uint8"))) & margin & (val > 0.002 * val[margin].max())
    j, i = np.nonzero(valid)
    if not len(i):
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32), np.empty(0)
    loc = (np.float32(np.c_[i, j]) + 0.5) * (a.shape[1] / 1200) - 0.5
    pred = proj(np.linalg.inv(H), loc).astype("float32")
    uv = np.rint((pred + 0.5) * 1200 / W - 0.5).astype("int32").clip(0, 1199)
    allowed = cv.distanceTransform(mask_b, cv.DIST_L2, 5)[uv[:, 1], uv[:, 0]] > 36
    order = np.argsort(-val[j, i], kind="stable")
    # 优先填补原有点没有覆盖的局部区域
    buckets = {}
    gap = cKDTree(prior).query(loc)[0]
    for idx in order:
        if not allowed[idx] or gap[idx] < 50:
            continue
        cell = (i[idx] // 56, j[idx] // 56)
        slot = buckets.setdefault(cell, [])
        if not slot or (len(slot) == 1 and np.linalg.norm(loc[slot[0]] - loc[idx]) >= 75):
            slot.append(idx)
    ids = [v[r] for r in range(2) for v in buckets.values() if len(v) > r][:limit]
    if not ids:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32), np.empty(0)
    # H 只给搜索中心。只有正反向图像证据通过的观测才能成为输出候选。
    x, y, ok, conf = refine_pairs(a, b, loc[ids], pred[ids], H)
    ok &= (conf > 0.25) & (norm(proj(H, y) - x) < 13)
    return x[ok], y[ok], conf[ok]


def _refine_with_images(a, b, x, y):
    """仅迁移 C 版的观测和排序，交给主线第五步全部真实匹配点。"""
    # 仅重建第一步的视场掩膜，不重复做增强、血管分割与特征提取。
    mask_a = _field_of_view(cv.resize(a[:, :, 1], WORK_SIZE, interpolation=cv.INTER_AREA))
    mask_b = _field_of_view(cv.resize(b[:, :, 1], WORK_SIZE, interpolation=cv.INTER_AREA))
    h = sorted_estimate(x, y)
    xf, yf, keep, _ = refine_pairs(a, b, x, y, h)
    # 双向复核通过的行太少时保留前向跟踪及回退值，由下一轮 MAGSAC++ 筛选。
    if keep.sum() < max(8, 0.24 * len(x)):
        keep[:] = True
    u, v = xf[keep], yf[keep]
    prior = sorted_estimate(u, v)
    xx, yy, _ = extra_observations(a, b, mask_a, mask_b, u, prior)
    if len(xx):
        away = (cdist(xx, u).min(1) > 25) & (cdist(yy, v).min(1) > 25)
        xx, yy = xx[away], yy[away]
    x = np.vstack([u, xx])
    y = np.vstack([v, yy])
    order = consensus_order(x, y)
    return x[order], y[order]
