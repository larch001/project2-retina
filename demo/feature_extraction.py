"""③ 特征点：只用 ② 的血管分割结果，在骨架上取“交叉点”。

v11（推倒重来）——不混 SIFT 关键点、不取端点、不取粗血管点，只取骨架交汇点：
  1. ② 输出 vessels + skeleton（单像素骨架，骨架⊂血管）
  2. 对每个骨架像素算 3×3 邻域度数；度数 ≥3 → 分叉/交叉候选
  3. 相邻候选像素先膨胀成簇；每簇只留一个**真实骨架像素**（度数最大的，平局取离簇心最近的）
     → 点严格落在骨架上，所以也一定在 ② 的 vessels 里
  4. 打分 = 度数 + 0.25×该点血管粗细（distanceTransform）
  5. 4×4 网格每格取最高分的一个（全图覆盖，中间也有）→ 按分数补到 35 个；最小间距 28px
  6. 描述子：SIFT 128 维（主方向对齐、L2 归一化）
"""
import cv2 as cv
import numpy as np
from segmentation import segment

MIN_POINTS = 15
MAX_POINTS = 35
DESC_SIZE = 16.0
ORIENT_RADIUS = 10
ORIENT_BINS = 36
GRID = 4
MIN_SEP = 28.0


def _skeleton_of(gray, mask):
    try:
        return segment(gray, mask)[1]
    except Exception:
        return None


def _junction_points(skeleton, vessels=None):
    """从骨架取交叉点候选：返回 [(score, x, y)]，x,y 是真实骨架像素坐标。"""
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
    cx = sx / np.maximum(cnt, 1)
    cy = sy / np.maximum(cnt, 1)
    # 每簇里挑一个真实骨架像素：度数最大；平局取离簇心最近
    key = nb[ys, xs].astype(np.float64) * 1e6 - ((xs - cx[lab]) ** 2 + (ys - cy[lab]) ** 2)
    order = np.argsort(-key)
    taken = set()
    dt = None
    if vessels is not None:
        dt = cv.distanceTransform((vessels > 0).astype(np.uint8), cv.DIST_L2, 5)
    out = []
    for idx in order:
        i = int(lab[idx])
        if i in taken:
            continue
        taken.add(i)
        x, y = float(xs[idx]), float(ys[idx])
        thick = float(dt[int(y), int(x)]) if dt is not None else 1.0
        out.append((float(nb[int(y), int(x)]) + 0.25 * thick, x, y))
    return out


def _select(cand, shape, lo=MIN_POINTS, hi=MAX_POINTS, sep=MIN_SEP):
    cand = sorted(cand, key=lambda t: (-t[0], t[1], t[2]))
    h, w = shape[:2]
    chosen = []
    for gy in range(GRID):
        for gx in range(GRID):
            x0, x1 = gx * w / GRID, (gx + 1) * w / GRID
            y0, y1 = gy * h / GRID, (gy + 1) * h / GRID
            for _, x, y in cand:
                if x0 <= x < x1 and y0 <= y < y1:
                    chosen.append((x, y))
                    break
    for _, x, y in cand:
        if len(chosen) >= hi:
            break
        if all((x - u) ** 2 + (y - v) ** 2 >= sep ** 2 for u, v in chosen):
            chosen.append((x, y))
    if len(chosen) < lo:
        for _, x, y in cand:
            if len(chosen) >= lo:
                break
            if all((x - u) ** 2 + (y - v) ** 2 >= (sep / 2) ** 2 for u, v in chosen):
                chosen.append((x, y))
    return chosen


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
    """② 的骨架 → 只取交叉点（15–35 个）→ SIFT 描述子。"""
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
    points = _select(cand, gray.shape)
    if not points:
        raise ValueError('No junction points')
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

