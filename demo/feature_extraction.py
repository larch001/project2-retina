import cv2 as cv
import numpy as np
from segmentation import segment

NFEATURES = 6000      # SIFT 强响应点的上限
BIFUR_DEDUP = 6       # 分叉点按 6 像素网格去重（A/C 实验：6 比 10 好）
BIFUR_SIZE = 6.0      # 分叉点参与描述子计算时的等效关键点直径


def _skeleton_of(gray, mask):
    """取 ② 的骨架；② 出错时返回 None，让本模块退化为纯 SIFT，不拖垮整条流水线。"""
    try:
        return segment(gray, mask)[1]
    except Exception:
        return None


def _bifurcations(gray, mask):
    """从血管骨架上取分叉点（3×3 邻域内至少 3 个邻居的骨架像素）。

    骨架噪声多，原始分叉点数可达上万个，按网格去重后才能用。
    """
    skeleton = _skeleton_of(gray, mask)
    return [] if skeleton is None else _junctions(skeleton)


def _junctions(skeleton):
    neighbours = cv.filter2D((skeleton > 0).astype(np.float32), -1, np.ones((3, 3), np.float32))
    ys, xs = np.where((skeleton > 0) & (neighbours >= 4))
    seen, points = set(), []
    for x, y in zip(xs, ys):
        cell = (int(x) // BIFUR_DEDUP, int(y) // BIFUR_DEDUP)
        if cell not in seen:
            seen.add(cell)
            points.append((float(x), float(y)))
    return points


def features(gray, mask, original_shape):
    """SIFT 关键点 + 血管分叉点，统一用 128 维 SIFT 描述子表示。

    两路关键点互补：
      - SIFT 在全图找尺度/旋转稳定的结构，负责纹理和血管走向
      - 分叉点直接落在血管交汇处，而 GT 控制点几乎都在血管上
    实测（20 对）：纯 SIFT 4000 点 after_px 2.0669，并入分叉点后 1.9362。

    注意：分叉点来自 ② 的骨架，所以 ② 的实现会直接影响本模块的指标。
    """
    return features_with_skeleton(gray, mask, original_shape, _skeleton_of(gray, mask))


def features_with_skeleton(gray, mask, original_shape, skeleton):
    """Reuse the original FOV skeleton. None explicitly selects pure SIFT."""
    sift = cv.SIFT_create(nfeatures=NFEATURES)
    keypoints, desc = sift.detectAndCompute(gray, mask)
    if not keypoints:
        raise ValueError('No keypoints')
    xy = np.float32([k.pt for k in keypoints])

    points = [] if skeleton is None else _junctions(skeleton)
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

