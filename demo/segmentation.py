import cv2 as cv
import numpy as np


def segment(gray, mask):
    """用黑帽变换提取暗血管，返回候选区域及形态学骨架。"""
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (21,21))
    response = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)
    response[mask == 0] = 0
    _, vessels = cv.threshold(response, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (3,3))
    vessels = cv.morphologyEx(vessels, cv.MORPH_OPEN, cross)
    return vessels, skeletonize(vessels)

def skeletonize(vessels):
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (3,3))
    current = vessels.copy()
    skeleton = np.zeros_like(current)
    while cv.countNonZero(current):
        smaller = cv.erode(current, cross, borderValue=0)
        skeleton |= cv.subtract(current, cv.dilate(smaller, cross))
        current = smaller
    return skeleton

