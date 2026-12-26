"""眼底图像配准 C 版，独立运行，不改变 demo 的入口和五个模块。

仓库根目录执行 uv run python extras/d_matching_c.py train
读取 train/images/ 中的 *_1 和 *_2，默认另存到 out/d_matching_c/。
可用 --output 指定新的输出目录。只处理 2912×2912 的原图。
predict(a, b) 返回控制点、配准图、全局 H 和局部逆采样偏移场。
将移动图坐标投影到固定图时使用 forward_points(h, d, xy)。
"""

import argparse
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

# demo 内部以顶层模块名互相导入，与项目 compare.py 的搜索路径一致。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
from feature_extraction import features  # noqa: E402
from main import read_image, write_image  # noqa: E402
from matching import match  # noqa: E402
from preprocessing import preprocess  # noqa: E402
from registration import RANSAC_THRESHOLD, RNG_SEED  # noqa: E402

W = 2912
STEP = 16  # 位移场的格点间距，单位为原图像素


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


def spread_index(x, y, quality, dists, cap, weight):
    # 两端均远离旧点才奖励，450px 后饱和，外周孤点不再无限加分。
    used = np.zeros(len(x), bool)
    dist = np.zeros(len(x))
    for j in range(min(cap, len(x))):
        score = quality + weight * np.minimum(dist / 450.0, 1.0)
        score[used] = -np.inf
        i = np.argmax(score)
        used[i] = True
        dist = dists[i] if j == 0 else np.minimum(dist, dists[i])
    return np.flatnonzero(used)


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


def observations(a, b):
    """先在团队原始匹配上定位，再到两张原图中精修和补点。"""
    gray_a, mask_a = preprocess(a)
    xa, da = features(gray_a, mask_a, a.shape)
    gray_b, mask_b = preprocess(b)
    xb, db = features(gray_b, mask_b, b.shape)
    x, y = match(xa, da, xb, db)
    h = sorted_estimate(x, y)
    xf, yf, keep, conf = refine_pairs(a, b, x, y, h)
    # 双向复核通过的行太少时保留前向跟踪及回退值，由下一轮 MAGSAC++ 筛选。
    if keep.sum() < max(8, 0.24 * len(x)):
        keep[:] = True
    u, v, q = xf[keep], yf[keep], conf[keep]
    prior = sorted_estimate(u, v)
    xx, yy, cc = extra_observations(a, b, mask_a, mask_b, u, prior)
    if len(xx):
        away = (cdist(xx, u).min(1) > 25) & (cdist(yy, v).min(1) > 25)
        xx, yy, cc = xx[away], yy[away], cc[away]
    return np.vstack([u, xx]), np.vstack([v, yy]), np.r_[q, cc]


def point_priority(x, y, conf, h):
    # 用邻居估本点应具有的局部残差，降低自拟合造成的过度自信
    res = proj(h, y) - x
    dist = cdist(x, x)
    ids = np.argsort(dist, axis=1)[:, 1 : min(9, len(x))]
    incons = norm(res - np.median(res[ids], axis=1))
    return 0.60 * conf + 0.28 / (1 + (incons / 1.8) ** 2) + 0.12 / (1 + (norm(res) / 3.0) ** 2)


def fit_and_select(x, y, conf):
    """用全部观测拟合 H，留出最多 20 对作为交付点，局部场使用全部内点。"""
    order = consensus_order(x, y)
    x, y, conf = x[order], y[order], conf[order]
    h, keep = estimate(x, y)
    x, y = x[keep], y[keep]
    quality = point_priority(x, y, conf[keep], h)
    dist = np.minimum(cdist(x, x), cdist(y, y))
    chosen = spread_index(x, y, quality, dist, 20, 0.15)
    return h, x, y, np.c_[x[chosen], y[chosen]]


# 逆采样坐标 F(p) = H^{-1}(p) + D(p)，单位为原图像素，D 的格点放在 16×16 小块中心。


def field_vals(d, p):
    t = np.clip((p + 0.5) / STEP - 0.5, 0, len(d) - 1.000001)
    i, j = np.int32(t).T
    dx, dy = (t - np.c_[i, j]).T
    return (1 - dy[:, None]) * ((1 - dx[:, None]) * d[j, i] + dx[:, None] * d[j, i + 1]) + dy[:, None] * (
        (1 - dx[:, None]) * d[j + 1, i] + dx[:, None] * d[j + 1, i + 1]
    )


def inverse_sample(h, d, p):
    return proj(np.linalg.inv(h), p) + field_vals(d, p)


def forward_points(h, d, q):
    p = proj(h, q)
    for _ in range(7):
        p = proj(h, q - field_vals(d, p))
    return p


def warp_corrected(b, h, d):
    # 对应 OpenCV 半像素中心插值。原图只重采样一次。
    full = cv.resize(d, (W, W), interpolation=cv.INTER_LINEAR)
    out = np.empty_like(b)
    inv = np.linalg.inv(h)
    for y in range(0, W, 192):
        k = min(W - y, 192)
        r, c = np.mgrid[y : y + k, :W]
        lookup = proj(inv, np.c_[c.ravel(), r.ravel()]).reshape(k, W, 2).astype("float32")
        lookup += full[y : y + k]
        out[y : y + k] = cv.remap(b, lookup, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
    return out


def residual_controls(h, x, y):
    # 离群保护依据位移残差相对邻居的偏差，不用人工点。
    d = cdist(x, x)
    v = y - proj(np.linalg.inv(h), x)
    ids = d.argsort(1)[:, 1 : min(9, len(x))]
    diff = norm(v - np.median(v[ids], axis=1))
    w = 1 / (1 + (diff / 2.25) ** 2)
    return v, w


def local_field(h, x, y):
    """先拟合大范围的 245 px 平滑位移，再用 105 px 尺度修正剩余偏差。"""
    v, w = residual_controls(h, x, y)
    n = W // STEP
    u = np.clip((x + 0.5) / STEP - 0.5, 0, n - 1.000001)
    i, j = u.astype(int).T
    rx, ry = (u - np.c_[i, j]).T

    def smooth(obs, sig, ridge):
        mat = np.zeros((n, n, 3), "float64")
        values = w[:, None] * np.column_stack([obs, np.ones(len(x))])
        for ii, wx in ((i, 1 - rx), (i + 1, rx)):
            for jj, wy in ((j, 1 - ry), (j + 1, ry)):
                np.add.at(mat, (jj, ii), values * (wx * wy)[:, None])
        k = sig / STEP
        v2 = cv.GaussianBlur(mat, (0, 0), k, borderType=cv.BORDER_CONSTANT) * (2 * np.pi * k * k)
        return v2[:, :, :2] / (v2[:, :, 2:] + ridge)

    base = smooth(v, 245.0, 0.35)
    field = base + smooth(v - field_vals(base, x), 105.0, 0.80)
    return field.astype("float32")


def check_field(h, d):
    r, c = np.mgrid[: len(d), : len(d)]
    p = (np.c_[c.ravel(), r.ravel()] + 0.5) * STEP - 0.5
    q = inverse_sample(h, d, p)
    z = q.reshape(*d.shape)
    dy, dx = np.gradient(z, STEP, axis=(0, 1))
    det = dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]
    q = q[::17]
    cyc = norm(inverse_sample(h, d, forward_points(h, d, q)) - q).max()
    if det.min() < 0.10 or not np.isfinite(det).all() or not np.isfinite(cyc) or cyc > 0.01:
        raise ValueError("格点雅可比或往返检查失败")
    return dict(det_min=det.min(), cycle_max=cyc, amp=float(np.max(np.linalg.norm(d, axis=2))))


def predict(a, b):
    """对两张 BGR 原图进行配准。控制点按固定图 x,y 和移动图 x,y 排列。"""
    if a.shape != (W, W, 3) or b.shape != a.shape:
        raise ValueError("C 版仅支持 2912×2912 三通道原图")
    h, x, y, points = fit_and_select(*observations(a, b))
    d = local_field(h, x, y)
    try:
        check_field(h, d)
    except ValueError:
        print("局部场检查失败，本对使用全局变换")
        d.fill(0)
    out = warp_corrected(b, h, d) if np.any(d) else cv.warpPerspective(b, h, (W, W))
    if len(points) < 4 or not np.isfinite(points).all() or points.min() < 0 or points.max() >= W:
        raise ValueError("导出控制点不足、非有限或越界")
    return points, out, h, d


def image_pairs(folder):
    """按编号配对，允许 JPG 和 PNG 混用，遇到重名或缺图时明确报错。"""
    if not folder.is_dir():
        raise FileNotFoundError(f"未找到输入目录 {folder}")
    groups = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        key, _, side = path.stem.rpartition("_")
        if not key or side not in ("1", "2"):
            continue
        pair = groups.setdefault(key, {})
        if side in pair:
            raise ValueError(f"{key}_{side} 对应多张图像")
        pair[side] = path
    if not groups:
        raise ValueError(f"{folder} 下没有 *_1 和 *_2 图像")
    for key, pair in groups.items():
        if len(pair) != 2:
            raise ValueError(f"{key} 缺少配对图像")
    return [(key, pair["1"], pair["2"]) for key, pair in groups.items()]


def run_demo(root, output):
    """只读 root/images，向独立输出目录写点文件和配准图，返回每对的 (H, D)。"""
    root = Path(root).resolve()
    output = Path(output).resolve()
    pairs = image_pairs(root / "images")
    point_dir = output / "points"
    image_dir = output / "registred_images"  # 与课程目录的拼写一致
    if output == root or point_dir.resolve() == (root / "points").resolve():
        raise ValueError("需指定独立的输出目录，避免覆盖输入目录中的标注")
    for key, _, moving in pairs:
        for target in (point_dir / f"control_points_{key}.txt", image_dir / moving.name):
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"{target} 已存在，请用 --output 指定新目录")
    point_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    maps = {}
    for key, fixed, moving in pairs:
        points, image, h, d = predict(read_image(fixed), read_image(moving))
        np.savetxt(point_dir / f"control_points_{key}.txt", points, fmt="%.3f")
        write_image(image_dir / moving.name, image)
        maps[key] = (h, d)
        print(key, len(points), "对控制点", flush=True)
    return maps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="眼底配准 C 版，结果另存，不修改团队 demo")
    parser.add_argument("root", type=Path, help="含 images/ 的目录，如 train 或 demo")
    parser.add_argument("--output", type=Path, default=Path("out/d_matching_c"), help="独立输出目录")
    args = parser.parse_args()
    maps = run_demo(args.root, args.output)
    print("完成", len(maps), "对，输出到", args.output.resolve())
