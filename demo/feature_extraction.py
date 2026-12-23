"""③ 特征点：只用 ② 的血管骨架，挑 15–35 个关键点。

不撒几千个 SIFT 点了，全部来自 segmentation 输出的 skeleton：
  1. 剪毛刺：去掉长度 < SPUR_LENGTH 的短分支（分割骨架的细小噪点）
  2. 候选点（都在骨架上）：
       - 交叉/分叉点：3×3 邻域度数 ≥3（三叉 / 四叉）
       - 端点（尖端点）：度数 ==1
       - 粗血管的"大点"：distance transform 的局部大值
  3. 选 15–35 个：4×4 网格保证全图覆盖（含中间），再按分数补到 35 个
  4. 描述子：SIFT 描述子（128 维，主方向对齐，L2 归一化）
"""
import cv2 as cv
import numpy as np

from segmentation import segment

MIN_POINTS = 15       # 每张图至少挑这么多
MAX_POINTS = 35       # 每张图最多这么多
SPUR_LENGTH = 12      # < 12px 的短分支当毛刺剪掉
DESC_SIZE = 16.0      # 描述子的等效关键点直径
ORIENT_RADIUS = 10    # 主方向估计的窗口半径
ORIENT_BINS = 36      # 梯度方向直方图 bin 数
GRID = 4              # 4×4 网格覆盖
MIN_SEP = 28.0        # 点之间最小间距


def _skeleton_of(gray, mask):
    """取 ② 的骨架；② 出错时返回 None。"""
    try:
        return segment(gray, mask)[1]
    except Exception:
        return None


def _neighbours(skeleton):
    """每个像素的 8 邻域骨架邻居数（不算自己）。"""
    f = (skeleton > 0).astype(np.float32)
    return np.rint(cv.filter2D(f, -1, np.ones((3, 3), np.float32))).astype(np.int32) \
        - (skeleton > 0).astype(np.int32)


def _prune_spurs(skeleton, min_len=SPUR_LENGTH, rounds=2):
    """剪毛刺：取掉分叉点后每段分支是一个连通域，长度 < min_len 的删掉。"""
    sk = (skeleton > 0).astype(np.uint8).copy()
    for _ in range(rounds):
        nb = _neighbours(sk)
        jm = ((sk > 0) & (nb >= 3)).astype(np.uint8)
        work = ((sk > 0) & (jm == 0)).astype(np.uint8)
        count, labels, stats, _ = cv.connectedComponentsWithStats(work, connectivity=8)
        removed = False
        small = np.flatnonzero(stats[:, cv.CC_STAT_AREA] < min_len)
        small = small[small > 0]                      # 0 是背景
        if len(small):
            sk[np.isin(labels, small)] = 0
            removed = True
        if not removed:
            break
    return sk


def _candidates(gray, skeleton, vessels=None):
    """返回候选点 [(score, x, y, kind)]，kind: 0 分叉 / 1 端点 / 2 粗血管大点。"""
    sk = _prune_spurs(skeleton)
    nb = _neighbours(sk)
    cand = []

    # 1) 分叉 / 交叉点：先把相邻的分叉像素并成簇，取质心
    jm = ((sk > 0) & (nb >= 3)).astype(np.uint8)
    if jm.any():
        count, labels = cv.connectedComponents(cv.dilate(jm, np.ones((3, 3), np.uint8)), connectivity=8)
        ys, xs = np.where(jm > 0)
        lab = labels[ys, xs]
        cnt = np.bincount(lab, minlength=count)
        sx = np.bincount(lab, weights=xs, minlength=count)
        sy = np.bincount(lab, weights=ys, minlength=count)
        deg = np.zeros(count, np.float32)
        np.maximum.at(deg, lab, nb[ys, xs].astype(np.float32))
        for i in range(1, count):
            if cnt[i] == 0:
                continue
            cand.append((float(deg[i]) + 0.05 * min(int(cnt[i]), 20),
                         float(sx[i] / cnt[i]), float(sy[i] / cnt[i]), 0))

    # 2) 端点（尖尖）
    ys, xs = np.where((sk > 0) & (nb == 1))
    for x, y in zip(xs, ys):
        cand.append((1.5, float(x), float(y), 1))

    # 3) 粗血管的"大点"：distance transform 在骨架上的大值
    if vessels is not None:
        dt = cv.distanceTransform((vessels > 0).astype(np.uint8), cv.DIST_L2, 5)
        dts = dt * (sk > 0)
        flat = dts.ravel()
        order = np.argpartition(flat, -500)[-500:]
        order = order[np.argsort(flat[order])[::-1]]
        picked = []
        for idx in order:
            if flat[idx] < 2.0:
                break
            y, x = divmod(int(idx), sk.shape[1])
            if all((x - u) ** 2 + (y - v) ** 2 >= 500 for u, v in picked):
                picked.append((float(x), float(y)))
                cand.append((1.0 + float(flat[idx]) * 0.25, float(x), float(y), 2))
    return cand


def _select(cand, shape, lo=MIN_POINTS, hi=MAX_POINTS, sep=MIN_SEP):
    """选点：4×4 网格每个格子取最高分一个 → 再按分数补齐（最小间距 sep）→ 最多 hi 个。"""
    cand = sorted(cand, key=lambda t: (-t[0], t[1], t[2]))
    h, w = shape[:2]
    chosen = []
    for gy in range(GRID):
        for gx in range(GRID):
            x0, x1 = gx * w / GRID, (gx + 1) * w / GRID
            y0, y1 = gy * h / GRID, (gy + 1) * h / GRID
            for _, x, y, _kind in cand:
                if x0 <= x < x1 and y0 <= y < y1:
                    chosen.append((x, y))
                    break
    for _, x, y, _kind in cand:
        if len(chosen) >= hi:
            break
        if all((x - u) ** 2 + (y - v) ** 2 >= sep ** 2 for u, v in chosen):
            chosen.append((x, y))
    if len(chosen) < lo:  # 点太少就放宽间距，尽量凑够
        for _, x, y, _kind in cand:
            if len(chosen) >= lo:
                break
            if all((x - u) ** 2 + (y - v) ** 2 >= (sep / 2) ** 2 for u, v in chosen):
                chosen.append((x, y))
    return chosen


def _orientations(gray, points):
    """给每个点估主方向：Sobel 梯度 + 高斯加权方向直方图峰值（给 SIFT 描述子做旋转归一化）。"""
    if not points:
        return []
    src = gray.astype(np.float32)
    gx = cv.Sobel(src, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(src, cv.CV_32F, 0, 1, ksize=3)
    h, w = gray.shape
    radius, bins = ORIENT_RADIUS, ORIENT_BINS
    ys, xs = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    weight = np.exp(-(xs ** 2 + ys ** 2) / (2.0 * (radius / 2.0) ** 2)).astype(np.float32)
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
    """从 ② 的骨架挑 15–35 个关键点，返回 (xy, desc)。"""
    return features_with_skeleton(gray, mask, original_shape, _skeleton_of(gray, mask))


def features_with_skeleton(gray, mask, original_shape, skeleton):
    """骨架 → 候选点 → 选 15–35 个 → SIFT 描述子。"""
    if skeleton is None:
        # 骨架拿不到时兜底：用 SIFT 的 20 个强点
        sift = cv.SIFT_create(nfeatures=20)
        keypoints, desc = sift.detectAndCompute(gray, mask)
        if not keypoints:
            raise ValueError('No keypoints')
        xy = np.float32([k.pt for k in keypoints])
        desc = desc.astype(np.float32)
    else:
        vessels = None
        try:
            vessels = segment(gray, mask)[0]
        except Exception:
            vessels = None
        cand = _candidates(gray, skeleton, vessels)
        points = _select(cand, gray.shape)
        if not points:
            raise ValueError('No keypoints')
        angles = _orientations(gray, points)
        anchors = [cv.KeyPoint(x, y, DESC_SIZE, a) for (x, y), a in zip(points, angles)]
        _, desc = cv.SIFT_create().compute(gray, anchors)
        # compute() 可能丢掉越界点：长度不齐就退到无方向的版本再试一次
        if desc is None or len(desc) != len(points):
            anchors = [cv.KeyPoint(x, y, DESC_SIZE) for x, y in points]
            _, desc = cv.SIFT_create().compute(gray, anchors)
        if desc is None or len(desc) != len(points):
            raise ValueError('No descriptors')
        xy = np.float32(points)

    # 1200x1200 坐标换算回原图坐标（+0.5 / -0.5 是像素中心对齐）
    scale = np.array(original_shape[1::-1], np.float32) / np.array(gray.shape[::-1], np.float32)
    xy = (xy + 0.5) * scale - 0.5

    # SIFT 描述子范数约 512，归一到单位长度（match 里用点积做余弦）
    desc = desc.astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
    return xy, desc
