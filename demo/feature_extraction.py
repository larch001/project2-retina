"""③ 特征点：只用 ② 的血管骨架，只取“真正的交叉点”。

v12：在 v11 的基础上收紧“交叉点”的判定。
  v11 的候选只是「邻域度数≥3 的骨架像素」，但 ② 的骨架在交汇处是粘连的粗团，
  局部环上数分支会得到 2–12 条，并不是干净的交叉点。
  v12 改为：
  1. ② 的 skeleton → 度数≥3 的像素 → 膨胀成簇
  2. 每簇的**质心吸附到最近的骨架像素**当候选点
  3. 以候选点为圆心、半径 8 的环上数骨架连通段数（arms）
     → 只保留 arms==3（Y 型分叉）或 arms==4（X 型交叉）的“真交叉点”
  4. 打分 = arms + 0.25 × 粗细（distanceTransform）
  5. 4×4 网格覆盖 → 按分数补到 35 个（最小间距 28px）
  6. 描述子：SIFT 128 维（主方向对齐，L2 归一化）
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
GRID = 5
MIN_SEP = 28.0
ARM_RADIUS = 8
BORDER_MARGIN = 40     # 离 FOV 边界 <40px 的候选丢弃（② 的骨架在周边有一圈毛刺）
OTHER_POINTS = 5       # 每张图最多带几个“其它明显点”（骨架端点里较粗的）


def _skeleton_of(gray, mask):
    try:
        return segment(gray, mask)[1]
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


def _junction_points(skeleton, vessels=None, strict=True):
    """② 骨架上的真交叉点：返回 [(score, x, y)]，x,y 是骨架像素上的真实坐标。"""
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
    dt = None
    if vessels is not None:
        dt = cv.distanceTransform((vessels > 0).astype(np.uint8), cv.DIST_L2, 5)
    out = []
    for x, y in reps:
        x, y = int(x), int(y)
        a = _arms(sk, x, y)
        if strict and a not in (3, 4):          # 只要真交叉：Y 分叉或 X 交叉
            continue
        thick = float(dt[y, x]) if dt is not None else 1.0
        out.append((float(a) + 0.25 * thick, float(x), float(y)))
    return out


def _other_candidates(skeleton, vessels, mask):
    """辅助点：骨架端点里“较粗”的那些（尖尖的血管末梢），只用来补网格里的空位。

    返回 [(score, x, y)]。分数刻意低于交叉点，网格里已有交叉点时不会替换。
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
        if dist[y, x] < BORDER_MARGIN or dt[y, x] < 1.5:
            continue
        out.append((1.0 + 0.25 * float(dt[y, x]), float(x), float(y)))
    return out


def _select(cand, shape, lo=MIN_POINTS, hi=MAX_POINTS, sep=MIN_SEP, other=None):
    """选点：5×5 网格每格最高的一个 → 剩下的用最远点采样（farthest point）补到 hi 个。

    之前（v14）是"每格一个 + 按分数补"，会沿着同一条分支扎堆、中间空白。
    现在补点用最远点采样：每次选离已有点最远的候选，整幅图铺得开。
    """
    cand = sorted(cand, key=lambda t: (-t[0], t[1], t[2]))
    other = sorted(other or [], key=lambda t: (-t[0], t[1], t[2]))
    h, w = shape[:2]
    chosen, used = [], set()
    for gy in range(GRID):
        for gx in range(GRID):
            x0, x1 = gx * w / GRID, (gx + 1) * w / GRID
            y0, y1 = gy * h / GRID, (gy + 1) * h / GRID
            for k, (_, x, y) in enumerate(cand):
                if (x0 <= x < x1 and y0 <= y < y1
                        and all((x - u) ** 2 + (y - v) ** 2 >= sep ** 2 for u, v in chosen)):
                    chosen.append((x, y))
                    used.add(k)
                    break
            else:
                # 这一格没有交叉点 → 用一个“明显的点”补位
                for _, x, y in other:
                    if x0 <= x < x1 and y0 <= y < y1 and all(
                            (x - u) ** 2 + (y - v) ** 2 >= sep ** 2 for u, v in chosen):
                        chosen.append((x, y))
                        break
    # 最远点采样补足交叉点（留出 OTHER_POINTS 个名额给“其它明显点”）
    budget = hi - (min(OTHER_POINTS, len(other)) if other else 0)
    if chosen:
        pts = np.float32([[x, y] for _, x, y in cand])
        dist = np.min(np.linalg.norm(pts[:, None] - np.float32(chosen)[None], axis=2), axis=1)
        dist[list(used)] = -1
        while len(chosen) < budget:
            k = int(np.argmax(dist))
            if dist[k] < sep / 2:      # 实在没地方可放就停
                break
            x, y = cand[k][1], cand[k][2]
            chosen.append((x, y))
            used.add(k)
            dist = np.minimum(dist, np.linalg.norm(pts - pts[k], axis=1))
            dist[list(used)] = -1
    # 再加几个“其它明显点”：骨架端点里较粗的（每次取离已有点最远的那个）
    used_other = set()
    for _ in range(OTHER_POINTS):
        if len(chosen) >= hi or not other:
            break
        best, best_d = -1, -1.0
        for j, (_, x, y) in enumerate(other):
            if j in used_other:
                continue
            d = min(((x - u) ** 2 + (y - v) ** 2) ** 0.5 for u, v in chosen) if chosen else 1e9
            if d > best_d:
                best, best_d = j, d
        if best < 0 or best_d < sep:
            break
        used_other.add(best)
        chosen.append((other[best][1], other[best][2]))
    return chosen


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


def features(gray, mask, original_shape):
    """② 的骨架 → 只取真交叉点（15–35 个）→ SIFT 描述子。"""
    try:
        vessels, skeleton = segment(gray, mask)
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
    cand = _junction_points(skeleton, vessels)
    cand = _interior(cand, mask)
    if not cand:
        cand = _junction_points(skeleton, vessels, strict=False)   # 兜底：放宽成度数≥3
        cand = _interior(cand, mask)
    other = _other_candidates(skeleton, vessels, mask)
    points = _select(cand, gray.shape, other=other) if cand else []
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
