"""③ 特征点：只用 ② 的 B20 血管骨架，取全部交叉点。

v23 (2026-12-24)：
  1. skeleton → 度数≥3 → 膨胀成簇 → 质心吸附到骨架像素
  2. 多半径(6/8/10/15)环上分支数判定；quality = 0.4·粗细 + 0.4·稳定性 + 0.2·对比度
  3. 不输出端点；quality 排序 + 粗细自适应去重 + 18px 链合并
  4. 描述子：SIFT 128 维（主方向对齐，L2 归一化）
"""
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from segmentation import segment

DESC_SIZE = 16.0
ORIENT_RADIUS = 10
ORIENT_BINS = 36
ARM_RADIUS = 8
BORDER_MARGIN = 40
STABILITY_RADII = (6, 8, 10, 15)
MIN_BRANCH_VOTES = 1
CONTRAST_RADIUS = 12
DEDUP_FACTOR = 1.5
DEDUP_MIN = 4.0
CHAIN_RADIUS = 18.0
CHAIN_MIN_SIZE = 4


def _skeleton_of(gray, mask):
    try:
        return segment(gray, mask, "B20")[1]
    except Exception:
        return None


def _arms(skeleton, x, y, radius=ARM_RADIUS):
    y0, y1, x0, x1 = y - radius, y + radius + 1, x - radius, x + radius + 1
    if y0 < 0 or x0 < 0 or y1 > skeleton.shape[0] or x1 > skeleton.shape[1]:
        return -1
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    ring = (((xx ** 2 + yy ** 2) >= (radius - 0.5) ** 2)
            & ((xx ** 2 + yy ** 2) <= (radius + 0.5) ** 2))
    return cv.connectedComponentsWithStats(
        ((skeleton[y0:y1, x0:x1] > 0) & ring).astype(np.uint8), connectivity=8)[0] - 1


def _junction_points(gray, skeleton, vessels=None, strict=True):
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
    cents = np.c_[np.bincount(lab, weights=xs, minlength=count) / np.maximum(cnt, 1),
                   np.bincount(lab, weights=ys, minlength=count) / np.maximum(cnt, 1)][1:]
    _, idx = cKDTree(np.c_[xs, ys]).query(cents)
    reps = np.c_[xs[idx], ys[idx]]
    dt = cv.distanceTransform((vessels > 0).astype(np.uint8), cv.DIST_L2, 5) if vessels is not None else None
    gray32 = gray.astype(np.float32)
    cr = CONTRAST_RADIUS
    yy, xx = np.mgrid[-cr:cr + 1, -cr:cr + 1]
    ring = ((xx ** 2 + yy ** 2) >= (cr - 1) ** 2) & ((xx ** 2 + yy ** 2) <= cr ** 2)
    rows = []
    for x, y in reps:
        x, y = int(x), int(y)
        vals = [_arms(sk, x, y, r) for r in STABILITY_RADII]
        a8 = vals[1]
        if strict and a8 not in (3, 4) and sum(1 for v in vals if v >= 3) < MIN_BRANCH_VOTES:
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

    thick_a = np.array([r[2] for r in rows], np.float32)
    agree_a = np.array([r[3] for r in rows], np.float32)
    contrast_a = np.array([r[4] for r in rows], np.float32)
    quality = 0.4 * _norm(thick_a) + 0.4 * _norm(agree_a) + 0.2 * _norm(contrast_a)
    return [(float(quality[i]), float(rows[i][0]), float(rows[i][1])) for i in range(len(rows))]


def _interior(cand, mask, margin=BORDER_MARGIN):
    if mask is None or not cand:
        return cand
    dist = cv.distanceTransform((mask > 0).astype(np.uint8), cv.DIST_L2, 5)
    return [c for c in cand if dist[int(c[2]), int(c[1])] >= margin]


def _orientations(gray, points):
    if not points:
        return []
    src = gray.astype(np.float32)
    gx, gy = cv.Sobel(src, cv.CV_32F, 1, 0, ksize=3), cv.Sobel(src, cv.CV_32F, 0, 1, ksize=3)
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


def _fallback_sift(gray, mask, shape):
    """没有骨架时用 SIFT 20 个强点兜底（不调 segment，测试也要求这一点）。"""
    kp, desc = cv.SIFT_create(nfeatures=20).detectAndCompute(gray, mask)
    if not kp:
        raise ValueError('No keypoints')
    xy = np.float32([k.pt for k in kp])
    scale = np.array(shape[1::-1], np.float32) / np.array(gray.shape[::-1], np.float32)
    xy = (xy + 0.5) * scale - 0.5
    desc = desc.astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
    return xy, desc


def _make_result(points, desc, original_shape, gray_shape):
    """坐标换算回原图 + 描述子 L2 归一化。"""
    xy = np.float32(points)
    scale = np.array(original_shape[1::-1], np.float32) / np.array(gray_shape[::-1], np.float32)
    xy = (xy + 0.5) * scale - 0.5
    desc = desc.astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
    return xy, desc


def features(gray, mask, original_shape):
    try:
        vessels, skeleton = segment(gray, mask, "B20")
    except TypeError:
        try:
            vessels, skeleton = segment(gray, mask)
        except Exception:
            vessels, skeleton = None, None
    except Exception:
        vessels, skeleton = None, None
    return features_with_skeleton(gray, mask, original_shape, skeleton, vessels)


def features_with_skeleton(gray, mask, original_shape, skeleton, vessels=None):
    if skeleton is None:
        return _fallback_sift(gray, mask, original_shape)
    cand = _junction_points(gray, skeleton, vessels)
    cand = _interior(cand, mask)
    if not cand:
        cand = _interior(_junction_points(gray, skeleton, vessels, strict=False), mask)
    cand_sorted = sorted(cand, key=lambda t: (-t[0], t[1], t[2]))
    dt = cv.distanceTransform((vessels > 0).astype(np.uint8), cv.DIST_L2, 5) if vessels is not None \
         else np.ones(gray.shape, np.float32)
    selected, selected_dt = [], []
    for _, x, y in cand_sorted:
        thick = float(dt[int(y), int(x)])
        if all((x - u) ** 2 + (y - v) ** 2 >= max(DEDUP_MIN, DEDUP_FACTOR * max(thick, t2)) ** 2
               for (u, v), t2 in zip(selected, selected_dt)):
            selected.append((x, y))
            selected_dt.append(thick)
    points = _collapse_chains([(float(x), float(y)) for x, y in selected])
    if not points:
        return _fallback_sift(gray, mask, original_shape)
    angles = _orientations(gray, points)
    anchors = [cv.KeyPoint(x, y, DESC_SIZE, a) for (x, y), a in zip(points, angles)]
    _, desc = cv.SIFT_create().compute(gray, anchors)
    if desc is None or len(desc) != len(points):
        anchors = [cv.KeyPoint(x, y, DESC_SIZE) for x, y in points]
        _, desc = cv.SIFT_create().compute(gray, anchors)
    if desc is None or len(desc) != len(points):
        raise ValueError('No descriptors')
    return _make_result(points, desc, original_shape, gray.shape)