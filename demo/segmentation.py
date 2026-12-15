import cv2 as cv
import numpy as np

BLACKHAT_KERNEL = 21   # 黑帽结构元尺寸，决定能检出多粗的血管
OPEN_KERNEL = 3        # 开运算核，去掉孤立的响应噪点


def segment(gray, mask):
    """黑帽变换 → 大津法二值化 → 开运算 → 细化。

    黑帽 = 原图 - 闭运算，能突出"比周围暗的细结构"，血管正好是暗的。
    大津法自动选阈值，开运算去掉孤立噪点。

    已知问题（实测）：一张图的骨架约 4.3 万像素，分叉点 1.7 万个，
    正常视网膜骨架应该只有几百个分叉。原因是黑帽响应在背景上也有噪点，
    细化之后每个噪点都变成了一个分叉。

    试过的清理方案及结果（都让血管路线变差，所以没有采用）：
      - 换 skimage 细化：分叉点 1.7 万 → 5400，但血管路线 2.13 → 2.21
      - 去小连通域(<100px) + skimage 细化：→ 4990，血管路线 → 2.28
      - 去小连通域(<300px)：→ 4253，血管路线 → 2.24
    原因：清理掉的小连通域里包含真实血管段，血管图变小后 ③ 能用的关键点变少。
    如果后续要提高血管质量，方向应该是换更强的血管增强（Frangi/Gabor），
    而不是在现有二值图上做形态学修剪。
    """
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (BLACKHAT_KERNEL, BLACKHAT_KERNEL))
    response = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)
    response[mask == 0] = 0
    _, vessels = cv.threshold(response, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (OPEN_KERNEL, OPEN_KERNEL))
    vessels = cv.morphologyEx(vessels, cv.MORPH_OPEN, cross)
    return vessels, skeletonize(vessels)


def skeletonize(vessels):
    """逐层腐蚀剥离，剩下的就是不能被去掉的骨架（单像素宽中心线）。"""
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    current = vessels.copy()
    skeleton = np.zeros_like(current)
    while cv.countNonZero(current):
        smaller = cv.erode(current, cross, borderValue=0)
        skeleton |= cv.subtract(current, cv.dilate(smaller, cross))
        current = smaller
    return skeleton