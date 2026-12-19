"""Retinal vessel segmentation. Select A-J via segment(..., method) or ACTIVE_METHOD."""


import cv2 as cv
import numpy as np

DEFAULT_METHOD = "C"
# 仅由 run_b.py 这类批量工具显式设置；不读环境变量，避免"同一份代码在不同机器上结果不同"。
ACTIVE_METHOD = None
# enhancement, cleanup, skeleton, threshold
METHODS = {
    "H": ("blackhat", "area", "zhang", "fov"),
    "I": ("blackhat", "area", "zhang", "fov_low"),
    "J": ("blackhat", "area", "zhang", "fov_high"),
    "A": ("blackhat", "open", "morph", "otsu"),
    "B": ("blackhat", "open", "zhang", "otsu"),
    "C": ("blackhat", "area", "zhang", "otsu"),
    "D": ("multi", "area", "zhang", "otsu"),
    "E": ("frangi", "area", "zhang", "otsu"),
    "F": ("fusion", "area", "zhang", "otsu"),
    "G": ("fusion", "area", "zhang", "double"),
}
CROSS = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))


def skeletonize(vessels):
    """Original morphology method, also used by the optional deep route."""
    current = vessels.copy()
    skeleton = np.zeros_like(current)
    while cv.countNonZero(current):
        smaller = cv.erode(current, CROSS, borderValue=0)
        skeleton |= cv.subtract(current, cv.dilate(smaller, CROSS))
        current = smaller
    return skeleton


def blackhat(gray, diameter):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (diameter, diameter))
    return cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)


def enhance(gray, valid, mode, cache):
    # cache belongs to exactly one image in segment_many.
    if mode in cache:
        return cache[mode]
    if mode == "blackhat":
        out = blackhat(gray, 21)
    elif mode == "multi":
        out = np.mean([blackhat(gray, k) for k in (9, 21, 35)], axis=0).astype(np.uint8)
    elif mode == "frangi":
        from skimage.filters import frangi

        small = cv.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        score = frangi(small.astype(np.float32) / 255, sigmas=(1, 2, 3), black_ridges=True)
        score = cv.resize(score, gray.shape[::-1])
        scale = max(float(np.percentile(score[valid], 99.8)), 1e-8)
        out = np.clip(score * (255 / scale), 0, 255).astype(np.uint8)
    else:
        out = cv.addWeighted(
            enhance(gray, valid, "multi", cache), 0.6, enhance(gray, valid, "frangi", cache), 0.4, 0
        )
    out[~valid] = 0
    cache[mode] = out
    return out


def segment_many(gray, mask, methods):
    valid = mask != 0
    cache = {}
    for name in methods:
        mode, cleanup, thin, threshold = METHODS[name]
        if not valid.any():
            yield name, np.zeros_like(gray), np.zeros_like(gray)
            continue
        response = enhance(gray, valid, mode, cache)
        t, binary = cv.threshold(response, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
        if threshold.startswith("fov"):
            # Estimate contrast only from the valid field supplied by module A.
            t, _ = cv.threshold(response[valid], 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
            ratio = {"fov": 1.0, "fov_low": 0.8, "fov_high": 1.2}[threshold]
            binary = ((response > ratio * t) & valid).astype(np.uint8) * 255
        if threshold == "double":
            from skimage.filters import apply_hysteresis_threshold

            binary = apply_hysteresis_threshold(response, t * 0.55, t).astype(np.uint8) * 255
        if cleanup == "open":
            vessels = cv.morphologyEx(binary, cv.MORPH_OPEN, CROSS)
        else:
            _, labels, stats, _ = cv.connectedComponentsWithStats(binary, connectivity=8)
            keep = stats[:, cv.CC_STAT_AREA] >= 50
            keep[0] = False
            vessels = keep[labels].astype(np.uint8) * 255
        if thin == "morph":
            skeleton = skeletonize(vessels)
        else:
            from skimage.morphology import skeletonize as thin_binary

            skeleton = thin_binary(vessels > 0, method="zhang").astype(np.uint8) * 255
        yield name, vessels, skeleton


def segment(gray, mask, method=None):
    name = (method or ACTIVE_METHOD or DEFAULT_METHOD).upper()
    if name not in METHODS:
        raise ValueError("Segmentation method must be A-J")
    _, vessels, skeleton = next(segment_many(gray, mask, [name]))
    return vessels, skeleton
