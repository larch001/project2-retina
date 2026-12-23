"""Retinal vessel segmentation. Select A-J or B20 via segment(..., method) or ACTIVE_METHOD."""

import cv2 as cv
import numpy as np

DEFAULT_METHOD = "C"
# 仅由 run_b.py 这类批量工具显式设置；不读环境变量，避免"同一份代码在不同机器上结果不同"。
ACTIVE_METHOD = None
# enhancement, cleanup, skeleton, threshold
METHODS = {
    "B20": ("dual_scale", "texture", "zhang", "adaptive"),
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
        if name == "B20":
            yield name, *_segment_b20(gray, mask)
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
        raise ValueError("Segmentation method must be A-J or B20")
    _, vessels, skeleton = next(segment_many(gray, mask, [name]))
    return vessels, skeleton


def _thin(v):
    from skimage.morphology import skeletonize as thin_binary

    return thin_binary(v > 0, method="zhang").astype(np.uint8)


def _components(v, n, seed=None):
    _, lab, st, _ = cv.connectedComponentsWithStats(v, connectivity=8)
    ok = st[:, 4] >= n
    if seed is not None:
        hit = np.zeros_like(ok)
        hit[lab[seed > 0]] = True
        ok &= hit
    ok[0] = False
    return ok[lab].astype("uint8") * 255


def _detect_vessels(
    gray,
    m,
):
    valid = m > 0
    bh = blackhat(gray, 31)
    t = cv.threshold(bh[valid], 0, 255, cv.THRESH_OTSU)[0]
    strong = np.uint8((bh > t) & valid) * 255
    strong = cv.morphologyEx(strong, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    strong[m == 0] = 0
    core = cv.distanceTransform(strong, cv.DIST_L2, 5) >= 3
    trunk = _components(strong, 300, core)
    # Smooth dark-line templates with unit positive mass and zero DC response.
    y, x = np.mgrid[-10:11, -10:11]
    src = gray.astype("float32")
    response = np.zeros_like(src)
    for theta in np.arange(12) * np.pi / 12:
        u = x * np.cos(theta) + y * np.sin(theta)
        v = y * np.cos(theta) - x * np.sin(theta)
        for sigma in (0.9, 1.6):
            narrow = np.exp(-0.5 * (v / sigma) ** 2 - 0.5 * (u / 4) ** 2)
            wide = np.exp(-0.5 * (v / (sigma * 2.7)) ** 2 - 0.5 * (u / 4) ** 2)
            ker = wide / wide.sum() - narrow / narrow.sum()
            ker /= ker[ker > 0].sum()
            np.maximum(response, cv.filter2D(src, -1, ker.astype("float32")), out=response)
    threshold = max(5, t * 0.32)
    fine = _components(np.uint8((response > threshold) & (bh > t * 0.33) & valid) * 255, 20)
    union = trunk | fine
    # Binary reconstruction = components of union intersecting trunk.
    recon = _components(union, 1, trunk)
    return union, recon, response, bh, t


def _protect_fovea(gray, v):
    # Central dark basin. Require contrast on at least 12/16 rays.
    small = cv.resize(gray, (300, 300), interpolation=cv.INTER_AREA).astype("float32")
    z = cv.GaussianBlur(small, (0, 0), 3.8)
    y, x = np.mgrid[85:215, 70:230]
    ring = np.stack(
        [z[y + round(18 * np.sin(t)), x + round(18 * np.cos(t))] for t in np.arange(16) * np.pi / 8]
    )
    diff = ring - z[y, x]
    score = np.median(diff, axis=0)
    score[(diff > 7).sum(0) < 12] = -1
    i = np.unravel_index(score.argmax(), score.shape)
    u, w = int(4 * x[i] + 2), int(4 * y[i] + 2)
    confidence = float(score[i])
    result = v.copy()
    if confidence >= 20:
        # Preserve continuous paths crossing the central disk. Remove local spurs.
        y, x = np.ogrid[-52:53, -52:53]
        circle = x * x + y * y <= 34**2
        patch = result[w - 52 : w + 53, u - 52 : u + 53]
        n, labels = cv.connectedComponents(np.uint8((patch > 0) & circle))
        for j in range(1, n):
            region = labels == j
            contact = cv.dilate(region.astype("uint8"), np.ones((3, 3), np.uint8)) & np.uint8(
                (patch > 0) & ~circle
            )
            if cv.connectedComponents(contact)[0] <= 2:
                patch[region] = 0
    return result, (u, w, confidence)


def _smooth_boundary(v, m):
    # Single pass, only simple 8-neighbour boundary patterns, protect skeleton.
    sk = _thin(v)
    out = v.copy()
    target = cv.GaussianBlur(v, (5, 5), 0.82) > 127
    for a, b in [(0, 0), (1, 1), (0, 1), (1, 0)]:
        y, x = np.nonzero((target != (out > 0)) & (sk == 0) & (m > 0))
        valid = (y % 2 == a) & (x % 2 == b) & (y > 0) & (x > 0) & (y < v.shape[0] - 1) & (x < v.shape[1] - 1)
        y, x = y[valid], x[valid]
        nb = np.stack(
            [
                out[y + i, x + j] > 0
                for i, j in [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
            ]
        )
        ok = (np.sum(nb != np.roll(nb, 1, axis=0), axis=0) == 2) & (nb.sum(0) >= 2) & (nb.sum(0) <= 6)
        out[y[ok], x[ok]] = 255 * target[y[ok], x[ok]]
    return out


def _expand_weak(seed, m, response, bh, t, center):
    x, y, c = center
    weak = np.uint8((response > max(4, 0.24 * t)) & (bh > 0.25 * t) & (m > 0) & (seed == 0))
    if c >= 20:
        cv.circle(weak, (x, y), 34, 0, -1)
    # Only one expansion from the frozen second-round mask.
    contact = cv.dilate(seed, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv.connectedComponentsWithStats(weak, connectivity=8)
    keep = stats[:, 4] >= 10
    touch = np.bincount(lab[contact > 0], minlength=n) > 0
    # Avoid a thin rim around existing vessels.
    far = cv.dilate(seed, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))) == 0
    keep &= touch & (np.bincount(lab[far], minlength=n) >= 5)
    keep[0] = False
    add = keep[lab].astype(np.uint8) * 255
    return add


def _filter_parallel(a):
    # Count distinct parallel ridges on transverse profiles of NEW skeleton only.
    sk = _thin(a)
    y, x = np.nonzero(sk)
    if not len(y):
        return a.copy()
    h = cv.GaussianBlur(a.astype("float32"), (0, 0), 1.1)
    dx = cv.Sobel(h, cv.CV_32F, 1, 0)
    dy = cv.Sobel(h, cv.CV_32F, 0, 1)

    def avg(z):
        return cv.GaussianBlur(z, (0, 0), 4)[y, x]

    c = avg(dx * dx - dy * dy)
    s = avg(2 * dx * dy)
    angle = 0.5 * np.arctan2(s, c)
    valid = np.hypot(c, s) > 0.3 * avg(dx * dx + dy * dy)
    votes = np.zeros(len(x), bool)
    for k in range(12):
        t = k * np.pi / 12
        align = np.cos(2 * (angle - t))
        idx = np.flatnonzero(valid & (align >= np.cos(np.pi / 12 + 1e-5)))
        if not len(idx):
            continue
        j = valid & (align > np.cos(np.pi / 3))
        u, v = np.cos(t), np.sin(t)
        across = np.rint(x * u + y * v).astype(int) + 1800
        along = np.rint(y * u - x * v).astype(int) + 1800
        # sparse projection in strips, each shifted by half a window
        for offset in (0, 20):
            row = (along + offset) // 40
            hist = np.zeros((90, 3600), np.float32)
            np.add.at(hist, (row[j], across[j]), 1)
            mass = cv.boxFilter(hist, -1, (7, 1), normalize=False)
            peak = (mass >= 10) & (mass == cv.dilate(mass, np.ones((1, 15), np.uint8)))
            f = mass[row[idx, None], across[idx, None] + np.arange(-48, 49)]
            pk = peak[row[idx, None], across[idx, None] + np.arange(-48, 49)]
            left = np.argmax(pk, axis=1)
            right = 96 - np.argmax(pk[:, ::-1], axis=1)
            z = np.arange(97)[None, :]
            triple = (pk & (z >= left[:, None] + 10) & (z <= right[:, None] - 10)).any(1)
            votes[idx] |= triple & (f[:, 44:53].max(1) >= 10)
    n, lab = cv.connectedComponents(a)
    count = np.bincount(lab[y, x], minlength=n)
    hit = np.bincount(lab[y[votes], x[votes]], minlength=n)
    reject = (hit >= 7) & (hit >= 0.20 * count)
    # Do not reject a whole component if a long branch leaves the texture cluster.
    support = np.ones_like(a)
    support[y[votes], x[votes]] = 0
    outside = cv.distanceTransform(support, cv.DIST_L2, 5)[y, x] > 65
    reject[np.unique(lab[y[outside], x[outside]])] = False
    return np.where(reject[lab], 0, a).astype("uint8")


def _clean_fragments(g, v):
    sk = _thin(v)
    end = (sk > 0) & (cv.filter2D(sk, -1, np.ones((3, 3), np.uint8)) == 2)
    noisy = cv.boxFilter(end.astype("float32"), -1, (43, 43), normalize=False) >= 5
    zone = cv.dilate(noisy.astype("uint8"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (31, 31))) > 0
    # Require sustained dark center with brighter parallel flanks.
    z = cv.GaussianBlur(g.astype("float32"), (0, 0), 1.25)
    y, x = np.nonzero(zone & (v > 0))
    if not len(y):
        return v.copy()
    best = np.zeros(len(y), np.float32)
    for t in np.arange(16) * np.pi / 16:
        u, w = np.cos(t), np.sin(t)
        ker = np.zeros((19, 19), np.float32)
        cv.line(ker, (9 - round(9 * u), 9 - round(9 * w)), (9 + round(9 * u), 9 + round(9 * w)), 1)
        line = cv.filter2D(z, -1, ker / ker.sum())
        line = cv.copyMakeBorder(line, 9, 9, 9, 9, cv.BORDER_REFLECT_101)
        cen = line[9 + y, 9 + x]
        for r in (5, 9):
            a = line[9 + y + round(r * u), 9 + x - round(r * w)] - cen
            b = line[9 + y - round(r * u), 9 + x + round(r * w)] - cen
            best = np.maximum(best, np.minimum(a, b) * 0.65 + (a + b) * 0.175)
    out = v.copy()
    out[y[best < 10], x[best < 10]] = 0
    blur = cv.GaussianBlur(out, (5, 5), 1)
    out[zone & (blur < 110)] = 0
    solid = np.uint8(blur >= 108) * 255
    aligned = np.zeros_like(out)
    for t in np.arange(20) * np.pi / 20:
        u, w = round(10 * np.cos(t)), round(10 * np.sin(t))
        ker = np.zeros((21, 21), np.uint8)
        cv.line(ker, (10 - u, 10 - w), (10 + u, 10 + w), 1)
        aligned |= cv.morphologyEx(solid, cv.MORPH_OPEN, ker)
    out[zone & (cv.dilate(aligned, CROSS) == 0)] = 0
    out[zone & (cv.GaussianBlur(out, (5, 5), 1) < 116)] = 0
    n, labels, stats, _ = cv.connectedComponentsWithStats(out)
    keep = stats[:, 4] >= 220
    keep[labels[~zone]] = True
    keep[0] = False
    return np.uint8(keep[labels]) * 255


def _recover_isolated(g, prev, clean, union, recon, center):
    candidates = union & ~recon & ~prev
    cx, cy, confidence = center
    if confidence >= 20:
        cv.circle(candidates, (cx, cy), 34, 0, -1)
    n, lab, stats, _ = cv.connectedComponentsWithStats(candidates)
    sk = _thin(candidates)
    y, x = np.nonzero(sk)
    ids = lab[y, x]

    def count(i):
        return np.bincount(i, minlength=n)

    length = count(ids)
    tips = count(ids[cv.filter2D(sk, -1, np.ones((3, 3), np.uint8))[y, x] == 2])
    span = np.hypot(stats[:, 2], stats[:, 3])
    # Estimate local normals from the skeleton's second moments.
    f = sk.astype("float32")

    def box(a):
        return cv.boxFilter(a, -1, (13, 13), normalize=False)[y, x]

    w = box(f)
    xx, yy = np.meshgrid(np.arange(g.shape[1], dtype="float32"), np.arange(g.shape[0], dtype="float32"))
    u, v = box(xx * f) / w, box(yy * f) / w
    theta = 0.5 * np.arctan2(
        2 * (box(xx * yy * f) / w - u * v), box(xx * xx * f) / w - u * u - box(yy * yy * f) / w + v * v
    )
    z = cv.GaussianBlur(g.astype("float32"), (0, 0), 1)
    z = cv.copyMakeBorder(z, 7, 7, 7, 7, cv.BORDER_REFLECT_101)
    x = x + 7
    y = y + 7
    contrast = np.zeros(len(x))
    for r in (4, 7):
        dx = np.rint(-np.sin(theta) * r).astype(int)
        dy = np.rint(np.cos(theta) * r).astype(int)
        contrast = np.maximum(contrast, np.minimum(z[y + dy, x + dx], z[y - dy, x - dx]) - z[y, x])
    accept = (
        (span >= 36)
        & (length >= 30)
        & (length < 1.8 * span)
        & (tips <= 3 + length / 40)
        & (stats[:, 4] <= 6 * length)
    )
    accept &= (count(ids[contrast >= 6]) >= 0.62 * length) & (count(ids[contrast >= 10]) >= 0.35 * length)
    accept[0] = False
    add = np.uint8(accept[lab]) * 255
    return clean | add


def _segment_b20(gray, mask):
    """B20 uses module A's 1200-square coordinates. No file I/O or annotations."""
    if gray.shape != (1200, 1200):
        raise ValueError("B20 requires the 1200 x 1200 output of preprocess()")
    union, recon, response, bh, t = _detect_vessels(gray, mask)
    clean, center = _protect_fovea(gray, recon)
    seed = _smooth_boundary(clean, mask)
    extra = _expand_weak(seed, mask, response, bh, t, center)
    expanded = seed | _filter_parallel(extra)
    cleaned = _clean_fragments(gray, expanded)
    # Do not reintroduce fragments removed by cleanup.
    final = _recover_isolated(gray, expanded, cleaned, union, recon, center)
    return final, _thin(final) * 255
