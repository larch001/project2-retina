"""③ 特征点：SIFT 关键点 + 血管骨架分叉点（带去重合并）。

流程：
  1. SIFT 检测（尺度/旋转不变）—— nfeatures 个强响应点
  2. 骨架分叉/交叉点：3×3 邻域度数 ≥3，按 BIFUR_DEDUP 网格去重
  3. 与 SIFT 关键点去重：距 SIFT 点 < MERGE_RADIUS 的分叉点丢弃（避免同一位置重复）
  4. 两路都用 128 维 SIFT 描述子，L2 归一化后合并
"""
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from segmentation import segment

NFEATURES = 6000       # SIFT 强响应点的上限（A 实验：6000 最好）
BIFUR_DEDUP = 6        # 分叉点按 6 像素网格去重（C 实验：6 比 10/14 好）
BIFUR_SIZE = 6.0       # 分叉点描述子的等效直径
MERGE_RADIUS = 4.0     # 与 SIFT 点距离小于此值的分叉点丢弃


def _skeleton_of(gray, mask):
    """取 ② 的骨架；② 出错时返回 None，让本模块退化为纯 SIFT，不拖垮整条流水线。"""
    try:
        return segment(gray, mask)[1]
    except Exception:
        return None


def _junctions(skeleton):
    """骨架上 3×3 邻域度数 ≥3 的像素（分叉/交叉），按 BIFUR_DEDUP 网格去重。"""
    sk = (skeleton > 0).astype(np.float32)
    neighbours = cv.filter2D(sk, -1, np.ones((3, 3), np.float32))
    ys, xs = np.where((sk > 0) & (neighbours >= 4))
    seen, points = set(), []
    for x, y in zip(xs, ys):
        cell = (int(x) // BIFUR_DEDUP, int(y) // BIFUR_DEDUP)
        if cell not in seen:
            seen.add(cell)
            points.append((float(x), float(y)))
    return points


def _bifurcations(gray, mask):
    skeleton = _skeleton_of(gray, mask)
    return [] if skeleton is None else _junctions(skeleton)


def _merge_near(xy, points, radius):
    """去掉离已有 SIFT 关键点太近的分叉点（避免同一位置报两次）。"""
    if not points or len(xy) == 0:
        return points
    tree = cKDTree(xy)
    return [p for p in points if tree.query(p)[0] >= radius]


def features(gray, mask, original_shape):
    """SIFT 关键点 + 血管分叉点，统一用 128 维 SIFT 描述子表示。"""
    return features_with_skeleton(gray, mask, original_shape, _skeleton_of(gray, mask))


def features_with_skeleton(gray, mask, original_shape, skeleton):
    """SIFT + 骨架分叉点：去重合并后统一用 SIFT 描述子。"""
    sift = cv.SIFT_create(nfeatures=NFEATURES)
    keypoints, desc = sift.detectAndCompute(gray, mask)
    if not keypoints:
        raise ValueError('No keypoints')
    xy = np.float32([k.pt for k in keypoints])

    points = [] if skeleton is None else _junctions(skeleton)
    points = _merge_near(xy, points, MERGE_RADIUS)
    if points:
        anchors = [cv.KeyPoint(x, y, BIFUR_SIZE) for x, y in points]
        _, extra = sift.compute(gray, anchors)
        # compute() 可能丢弃越界关键点，长度不齐就放弃这一路，保证 xy 与 desc 对齐
        if extra is not None and len(extra) == len(points):
            xy = np.vstack([xy, np.float32(points)])
            desc = np.vstack([desc, extra])

    # 1200x1200 坐标换算回原图坐标（+0.5 / -0.5 是像素中心对齐）
    scale = np.array(original_shape[1::-1], np.float32) / np.array(gray.shape[::-1], np.float32)
    xy = (xy + 0.5) * scale - 0.5

    # OpenCV 的 SIFT 描述子范数约 512（为定点存储放大），必须归一到 1，
    # 否则 match() 里按余弦相关设定的 0.65 阈值永远成立。
    desc = desc.astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
    return xy, desc