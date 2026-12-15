import cv2 as cv
import numpy as np


def features(gray, mask, original_shape):
    """SIFT 关键点 + 128 维描述子。

    选择 SIFT 的理由：两张眼底图之间存在旋转和尺度差，角点邻域的灰度块
    对不上；SIFT 的关键点自带尺度和主方向，描述子对旋转不敏感。

    限制 nfeatures=4000：不限制时 SIFT 会在视网膜边缘和背景噪声上产生大量
    弱响应点，实测反而更差（after_px 从 2.60 升到 5.18 量级）。
    """
    sift = cv.SIFT_create(nfeatures=4000)
    kp, desc = sift.detectAndCompute(gray, mask)
    if not kp:
        raise ValueError('No keypoints')

    xy = np.float32([k.pt for k in kp])
    # 1200x1200 的坐标换算回原图坐标（+0.5 / -0.5 是像素中心对齐）
    scale = np.array(original_shape[1::-1], np.float32) / np.array(gray.shape[::-1], np.float32)
    xy = (xy + 0.5) * scale - 0.5

    # OpenCV 的 SIFT 描述子范数约 512（为定点存储放大），必须归一到 1，
    # 否则 match() 里按余弦相关设定的 0.65 阈值永远成立。
    desc = desc.astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
    return xy, desc