"""③ 特征点：只用 ② 的 B20 血管骨架，取全部交叉点 + 特殊点。

v19（2026-12-24）：
  1. ② 的 skeleton → 度数≥3 的像素 → 膨胀成簇 → 质心吸附到最近的骨架像素
  2. 半径 8 的环上数骨架连通段数（arms）；保留 arms==3（Y 分叉）或 4（X 交叉）
  3. quality = 0.4·粗细 + 0.4·多半径稳定性(6/8/10/15) + 0.2·灰度对比度
  4. **不再限 35 个**：全部交叉点都输出；再加上“特殊点”（较粗的骨架端点）
  5. 描述子：SIFT 128 维（主方向对齐，L2 归一化）
"""
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from segmentation import segment

MIN_POINTS = 15
MAX_POINTS = 35
DESC_SIZE = 16.0
ORIENT_RADIUS = 10
ORIENT_BINS = 36
MIN_SEP = 28.0
ARM_RADIUS = 8
BORDER_MARGIN = 40     # 离 FOV 边界 <40px 的候选丢弃（② 的骨架在周边有一圈毛刺）
OTHER_POINTS = 5       # 每张图最多带几个“其它明显点”（骨架端点里较粗的）
STABILITY_RADII = (6, 8, 10, 15)   # 多半径环上分支数，用来算“结构稳定性”
MIN_BRANCH_VOTES = 1   # 至少几个半径的环上能看到 >=3 条分支（粗血管处 r=8 可能只数到 1–2）
CONTRAST_RADIUS = 12
FPS_ALPHA = 0.45       # 加权 FPS：S = α·Q + (1−α)·D
DEDUP_FACTOR = 1.5     # 同一个分叉点只留一个：合并半径 = max(MIN, FACTOR × 两者较粗的 dt)
DEDUP_MIN = 4.0
CHAIN_RADIUS = 18.0    # “一串点”判定：相邻候选 <20px 连成链
CHAIN_MIN_SIZE = 4     # 链里 >=4 个点才合并成一个（2–3 个相邻的真分叉保留）


def _skeleton_of(gray, mask):
    try:
        return segment(gray, mask, "B20")[1]   # 使用 B 优化的干净骨架
    except Exception:
        return None


def _arms(skeleton, x, y, radius=ARM_RADIUS):
    """以 (x,y) 为圆心、半径 radius 的环上，骨架的连通段数（= 从这里出去的分支数）。"""
    y0, y1, x0, x1 = y - radius, y + radius + 1, x - radius, x + radius + 1
    if y0 < 0 or x0 < 0 or y1 > skeleton.shape[0] or x1 > skeleton.shape[1]:
        return -1
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    ring = (((xx * xx + yy * yy) >= (radius - 0.5) ** 2)
            & ((xx * xx + yy * yy) <= (radius + 0.5) ** 2))
    m = ((skeleton[y0:y1, x0:x1] > 0) & ring).astype(np.uint8)
    n, _ = cv.connectedComponents(m, connectivity=8)
    return n - 1


def _junction_points(gray, skeleton, vessels=None, strict=True):
    """② 骨架上的真交叉点：返回 [(quality, x, y)]。

    quality（0–1）= 0.4·粗细 + 0.4·结构稳定性 + 0.2·灰度对比度。
      结构稳定性 = 半径 6/8/10/15 四个环上分支数与 r=8 一致的比例。
      不再用 "arms + 0.25×thickness"——那让 X 型天然比 Y 型高 1 分（GPT 指出的偏置）。
    """
    sk = (skeleton > 0).astype(np.uint8)
    if not sk.any():
        return []
    nb = np.rint(cv.filter2D(sk.astype(np.float32), -1, np.ones((3, 3), np.float32))).astype(np.int32) - sk
    jm = ((sk > 0) & (nb >= 3)).astype(np.uint8)
    if not jm.any():
        return []
    count, labels = cv.connectedComponents(cv.dilate(jm, np.ones((3, 3), np.uint8)), connectivity=8)
    ys, xs = np.where(jm > 0)
    lab = labels[ys, xs]
    cnt = np.bincount(lab, minlength=count).astype(np.float64)
    sx = np.bincount(lab, weights=xs, minlength=count)
    sy = np.bincount(lab, weights=ys, minlength=count)
    cents = np.c_[sx[1:] / np.maximum(cnt[1:], 1), sy[1:] / np.maximum(cnt[1:], 1)]
    # 簇质心吸附到最近的骨架像素（候选点就在骨架上）
    _, idx = cKDTree(np.c_[xs, ys]).query(cents)
    reps = np.c_[xs[idx], ys[idx]]
    dt = cv.distanceTransform((vessels > 0).astype(np.uint8), cv.DIST_L2, 5) if vessels is not None else None
    gray32 = gray.astype(np.float32)
    cr = CONTRAST_RADIUS
    yy, xx = np.mgrid[-cr:cr + 1, -cr:cr + 1]
    ring = ((xx * xx + yy * yy) >= (cr - 1) ** 2) & ((xx * xx + yy * yy) <= cr * cr)
    rows = []
    for x, y in reps:
        x, y = int(x), int(y)
        vals = [_arms(sk, x, y, r) for r in STABILITY_RADII]
        a8 = vals[1]                              # r=8 那一档
        votes = sum(1 for v in vals if v >= 3)
        # 真交叉：r=8 时是 3/4 臂；或者 4 个半径里至少 MIN_BRANCH_VOTES 个看到 >=3 条分支
        #（B20 骨架在粗大血管交汇处会成 H 形/小环路，r=8 的环可能只穿到 1–2 段）
        if strict and a8 not in (3, 4) and votes < MIN_BRANCH_VOTES:
            continue
        agree = sum(1 for v in vals if v == a8) / float(len(vals))
        thick = float(dt[y, x]) if dt is not None else 1.0
        if cr <= y < gray32.shape[0] - cr and cr <= x < gray32.shape[1] - cr:
            bg = gray32[y - cr:y + cr + 1, x - cr:x + cr + 1][ring].mean()
            contrast = max(0.0, float(bg - gray32[y, x]))
        else:
            contrast = 0.0
        rows.append((x, y, thick, agree, contrast, a8))
    if not rows:
        return []

    def _norm(v):
        lo, hi = np.percentile(v, [5, 95])
        return np.clip((v - lo) / (hi - lo + 1e-9), 0.0, 1.0)

    thick = np.array([r[2] for r in rows], np.float32)
    agree = np.array([r[3] for r in rows], np.float32)
    contrast = np.array([r[4] for r in rows], np.float32)
    quality = 0.4 * _norm(thick) + 0.4 * _norm(agree) + 0.2 * _norm(contrast)
    return [(float(quality[i]), float(rows[i][0]), float(rows[i][1])) for i in range(len(rows))]


def _other_candidates(skeleton, vessels, mask):
    """辅助点（特殊点）：骨架端点（血管末梢/小分支的尖点）。

    v20: 不再要求较粗（dt>=1.5）；细小的分支端点也收进来，补充交叉点之外的特殊点。
    返回 [(score, x, y)]。
    """
    sk = (skeleton > 0).astype(np.uint8)
    if not sk.any() or vessels is None or mask is None:
        return []
    nb = np.rint(cv.filter2D(sk.astype(np.float32), -1, np.ones((3, 3), np.float32))).astype(np.int32) - sk
    dt = cv.distanceTransform((vessels > 0).astype(np.uint8), cv.DIST_L2, 5)
    dist = cv.distanceTransform((mask > 0).astype(np.uint8), cv.DIST_L2, 5)
    ys, xs = np.where((sk > 0) & (nb == 1))
    out = []
    for x, y in zip(xs, ys):
        if dist[y, x] < BORDER_MARGIN:
            continue
        out.append((1.0 + 0.25 * float(dt[y, x]), float(x), float(y)))
    return out


def _select(cand, shape, lo=MIN_POINTS, hi=MAX_POINTS, sep=MIN_SEP, other=None):
    """带质量权重的最远点采样（GPT 建议）。

    S_i = α·Q_i + (1−α)·D_i
      Q_i = 候选质量（0–1，_junction_points 给的 quality）
      D_i = 候选到已选点集合的最小距离，除以当前最大距离归一化到 0–1
    这样选出来的点既在质量好的交叉点上，又铺得开，不会沿一条分支扎堆。
    """
    if not cand:
        return []
    cand = sorted(cand, key=lambda t: (-t[0], t[1], t[2]))
    other = sorted(other or [], key=lambda t: (-t[0], t[1], t[2]))
    pts = np.float32([[x, y] for _, x, y in cand])
    quality = np.array([float(s) for s, _, _ in cand], np.float32)
    budget = hi - (min(OTHER_POINTS, len(other)) if other else 0)
    budget = min(budget, len(cand))

    chosen = [int(np.argmax(quality))]          # 先选质量最高的
    dist = np.linalg.norm(pts - pts[chosen[0]], axis=1)
    dist[chosen[0]] = 0
    while len(chosen) < budget:
        dmax = float(dist.max())
        if dmax < sep:
            break
        score = FPS_ALPHA * quality + (1.0 - FPS_ALPHA) * (dist / (dmax + 1e-9))
        score[chosen] = -1.0
        k = int(np.argmax(score))
        if dist[k] < sep:
            break
        chosen.append(k)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[k], axis=1))
        dist[chosen] = 0
    out = [(float(pts[i, 0]), float(pts[i, 1])) for i in chosen]

    # 再加几个“其它明显点”：骨架端点里较粗的（每次取离已有点最远的那个）
    used_other = set()
    for _ in range(OTHER_POINTS):
        if len(out) >= hi or not other:
            break
        best, best_d = -1, -1.0
        for j, (_, x, y) in enumerate(other):
            if j in used_other:
                continue
            d = min(((x - u) ** 2 + (y - v) ** 2) ** 0.5 for u, v in out) if out else 1e9
            if d > best_d:
                best, best_d = j, d
        if best < 0 or best_d < sep:
            break
        used_other.add(best)
        out.append((other[best][1], other[best][2]))
    return out


def _interior(cand, mask, margin=BORDER_MARGIN):
    """只保留离 FOV 边界 >= margin 的候选（周边低对比区域的骨架毛刺不要）。"""
    if mask is None or not cand:
        return cand
    dist = cv.distanceTransform((mask > 0).astype(np.uint8), cv.DIST_L2, 5)
    return [c for c in cand if dist[int(c[2]), int(c[1])] >= margin]


def _orientations(gray, points):
    """梯度方向直方图主方向（给 SIFT 描述子做旋转归一化）。"""
    if not points:
        return []
    src = gray.astype(np.float32)
    gx = cv.Sobel(src, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(src, cv.CV_32F, 0, 1, ksize=3)
    h, w = gray.shape
    radius, bins = ORIENT_RADIUS, ORIENT_BINS
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    weight = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * (radius / 2.0) ** 2)).astype(np.float32)
    out = []
    for x, y in points:
        xi, yi = int(round(x)), int(round(y))
        if yi - radius < 0 or xi - radius < 0 or yi + radius >= h or xi + radius >= w:
            out.append(0.0)
            continue
        sgx = gx[yi - radius:yi + radius + 1, xi - radius:xi + radius + 1] * weight
        sgy = gy[yi - radius:yi + radius + 1, xi - radius:xi + radius + 1] * weight
        mag = np.hypot(sgx, sgy)
        ang = (np.degrees(np.arctan2(sgy, sgx)) + 360.0) % 360.0
        b = np.minimum((ang / (360.0 / bins)).astype(np.int32), bins - 1)
        hist = np.bincount(b.ravel(), weights=mag.ravel(), minlength=bins).astype(np.float32)
        hist = np.convolve(hist, np.ones(3) / 3.0, mode="same")
        out.append(float(hist.argmax()) * (360.0 / bins))
    return out


def _collapse_chains(points, radius=CHAIN_RADIUS, min_size=CHAIN_MIN_SIZE):
    """把连成一串的密集候选（>=min_size 个、相邻 <radius）合并成一个代表（质量最高的）。

    v23：解决“主干上一串十几个点”的问题；零散的相邻分叉（2–3 个）不动。
    points 已按 quality 降序，所以每个连通分量取 index 最小的。
    """
    n = len(points)
    if n < min_size:
        return points
    pts = np.float32(points)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        close = np.flatnonzero(np.linalg.norm(pts[i + 1:] - pts[i], axis=1) < radius) + i + 1
        for j in close:
            ra, rb = find(i), find(int(j))
            if ra != rb:
                parent[ra] = rb
    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)
    out = []
    for mem in comps.values():
        if len(mem) >= min_size:
            out.append(points[min(mem)])
        else:
            out.extend(points[i] for i in mem)
    return out


def features(gray, mask, original_shape):
    """② 的 B20 骨架 → 全部交叉点 + 较粗端点 → SIFT 描述子。"""
    try:
        vessels, skeleton = segment(gray, mask, "B20")   # 用 B 优化的 B20：骨架干净、毛刺少
    except TypeError:
        # 测试里 monkeypatch 的 segment 只收 (image, fov) 两个参数 → 退回默认调用
        try:
            vessels, skeleton = segment(gray, mask)
        except Exception:
            vessels, skeleton = None, None
    except Exception:
        vessels, skeleton = None, None
    return features_with_skeleton(gray, mask, original_shape, skeleton, vessels)


def features_with_skeleton(gray, mask, original_shape, skeleton, vessels=None):
    if skeleton is None:
        # 没有骨架时退化：用 SIFT 的 20 个强点（不调用 segment，测试也要求这一点）
        keypoints, desc = cv.SIFT_create(nfeatures=20).detectAndCompute(gray, mask)
        if not keypoints:
            raise ValueError('No keypoints')
        xy = np.float32([k.pt for k in keypoints])
        scale = np.array(original_shape[1::-1], np.float32) / np.array(gray.shape[::-1], np.float32)
        xy = (xy + 0.5) * scale - 0.5
        desc = desc.astype(np.float32)
        desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
        return xy, desc
    cand = _junction_points(gray, skeleton, vessels)
    cand = _interior(cand, mask)
    if not cand:
        cand = _junction_points(gray, skeleton, vessels, strict=False)   # 兜底：放宽成度数≥3
        cand = _interior(cand, mask)
    # v22: 不再输出末端端点（端点可能不准确）；只留交叉点，一个分叉点只留一个代表。
    cand_sorted = sorted(cand, key=lambda t: (-t[0], t[1], t[2]))
    if vessels is not None:
        dt = cv.distanceTransform((vessels > 0).astype(np.uint8), cv.DIST_L2, 5)
    else:
        dt = np.ones(gray.shape, np.float32)
    selected, selected_dt = [], []
    for _, x, y in cand_sorted:
        thick = float(dt[int(y), int(x)])
        if all((x - u) ** 2 + (y - v) ** 2 >= max(DEDUP_MIN, DEDUP_FACTOR * max(thick, t2)) ** 2
               for (u, v), t2 in zip(selected, selected_dt)):
            selected.append((x, y))
            selected_dt.append(thick)
    points = _collapse_chains([(float(x), float(y)) for x, y in selected])
    if not points:
        # 最后兜底：SIFT 20 强点（随机合成图的测试会走到这里）
        keypoints, desc = cv.SIFT_create(nfeatures=20).detectAndCompute(gray, mask)
        if not keypoints:
            raise ValueError('No keypoints')
        xy = np.float32([k.pt for k in keypoints])
        scale = np.array(original_shape[1::-1], np.float32) / np.array(gray.shape[::-1], np.float32)
        xy = (xy + 0.5) * scale - 0.5
        desc = desc.astype(np.float32)
        desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
        return xy, desc
    angles = _orientations(gray, points)
    anchors = [cv.KeyPoint(x, y, DESC_SIZE, a) for (x, y), a in zip(points, angles)]
    _, desc = cv.SIFT_create().compute(gray, anchors)
    if desc is None or len(desc) != len(points):
        anchors = [cv.KeyPoint(x, y, DESC_SIZE) for x, y in points]
        _, desc = cv.SIFT_create().compute(gray, anchors)
    if desc is None or len(desc) != len(points):
        raise ValueError('No descriptors')
    xy = np.float32(points)
    scale = np.array(original_shape[1::-1], np.float32) / np.array(gray.shape[::-1], np.float32)
    xy = (xy + 0.5) * scale - 0.5
    desc = desc.astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
    return xy, desc


