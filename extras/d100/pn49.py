import cv2 as cv
import numpy as np


def local(g):
    residual = g.astype("f") - cv.GaussianBlur(g.astype("f"), (0, 0), 8)
    return np.uint8(np.clip(128 + 2 * residual, 0, 255))


def track(g, h, a, b, w):
    def flow(src, dst, p, q):
        z, ok, _ = cv.calcOpticalFlowPyrLK(
            src,
            dst,
            p,
            q.copy(),
            winSize=(w, w),
            maxLevel=0,
            flags=cv.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(3, 30, 0.01),
        )
        return z - q, ok.ravel() > 0

    dy, f = flow(g, h, a, b)
    dx, r = flow(h, g, b, a)

    def norm(v):
        return np.linalg.norm(v, axis=1)

    keep = f & r & (norm(dx + dy) < 1) & (norm(dx) < 4) & (norm(dy) < 4)
    return (dx - dy) * 0.25, keep


def adjust(g, h, x, y, shape, mode):
    scale = np.float32(shape[1::-1]) / np.float32(g.shape[::-1])
    a = (x + 0.5) / scale - 0.5
    b = (y + 0.5) / scale - 0.5
    if mode in ("N", "NM"):
        g, h = local(g), local(h)
    shift, keep = track(g, h, a, b, 25)
    if mode in ("M", "NM"):
        values = []
        votes = []
        for w in (15, 25, 35):
            z, ok = track(g, h, a, b, w)
            values.append(z)
            votes.append(ok)
        z = np.stack(values)
        med = np.median(z, axis=0)
        valid = np.stack(votes) & (np.linalg.norm(z - med, axis=2) < 0.4)
        n = valid.sum(0)
        keep = n >= 2
        shift = np.where(valid[:, :, None], z, 0).sum(0) / np.maximum(1, n[:, None])
    d = np.zeros_like(x)
    d[keep] = shift[keep] * scale
    return x + d, y - d, int(keep.sum())


def project(x, H):
    return cv.perspectiveTransform(x[:, None], H)[:, 0]


def prealigned(g, h, x, y, shape, H, normalize, window=25):
    scale = shape[1] / g.shape[1]
    T = np.array(
        [[scale, 0, (scale - 1) / 2], [0, scale, (scale - 1) / 2], [0, 0, 1.0]]
    )
    W = np.linalg.inv(T) @ H @ T
    warped = cv.warpPerspective(h, W, g.shape[::-1])
    if normalize:
        g, warped = local(g), local(warped)
    a = np.float32((x + 0.5) / scale - 0.5)
    shift, valid = track(g, warped, a, a, window)
    valid &= np.linalg.norm(project(y, H) - x, axis=1) < 10
    xx = x.copy()
    yy = y.copy()
    xx[valid] = x[valid] + shift[valid] * scale
    yy[valid] = project(x[valid] - shift[valid] * scale, np.linalg.inv(H))
    return xx, yy, int(valid.sum())


def pn49(g, h, x, y, shape):
    """Return refined coordinates for the unchanged project register() function."""
    a, b, _ = adjust(g, h, x, y, shape, "L25")
    cv.setRNGSeed(0)
    H, mask = cv.findHomography(b, a, method=cv.USAC_MAGSAC, ransacReprojThreshold=10.0)
    if H is None or not np.isfinite(H).all() or mask.sum() < 4:
        return x, y
    return prealigned(g, h, a, b, shape, H, True, 49)[:2]
