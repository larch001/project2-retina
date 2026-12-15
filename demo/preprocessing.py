import cv2 as cv
import numpy as np

WORK_SIZE = (1200, 1200)   # 流水线内部统一尺度
MASK_MIN_GRAY = 12         # 视场判定阈值：灰度大于它算视网膜
MASK_ERODE = 25            # 视场掩膜向内收缩，避开边缘黑边和高光


def preprocess(image):
    """取绿通道 → 统一到 1200×1200 → 直方图均衡 → 视场掩膜。

    为什么取绿通道：血红蛋白在绿光波段吸收最强，血管在绿通道里对比度最高。

    为什么必须做直方图均衡：实测去掉它之后 after_px 从 2.07 直接崩到 59.6，
    眼底图中心亮、边缘暗，不均衡的话 SIFT 在两个曝光不同的位置找不到对应点。

    为什么不用 CLAHE：实测 CLAHE(clip=2) 2.59、CLAHE(clip=4) 2.22，都比全局
    均衡的 2.07 差。全局均衡把两张图的直方图拉到同一条曲线上，反而更有利于
    跨图匹配；CLAHE 是分块自适应，两张图的块内增强不一致，描述子更难对齐。

    掩膜为什么腐蚀 25：避开视网膜边缘的黑边和高光，否则 SIFT 会在这些虚假
    边界上产生大量重复的关键点。腐蚀 15 → 2.10，腐蚀 35 → 2.06，25 在中间。
    """
    green = cv.resize(image[:, :, 1], WORK_SIZE, interpolation=cv.INTER_AREA)
    mask = cv.erode((green > MASK_MIN_GRAY).astype('uint8'),
                    np.ones((MASK_ERODE, MASK_ERODE), np.uint8))
    return cv.equalizeHist(green), mask