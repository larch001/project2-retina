import cv2 as cv
import numpy as np


def project(p, H):
    return cv.perspectiveTransform(p[:, None], H)[:, 0]


def anchors(g, j, v, m, n, H, scale, window=41):
    T = np.array(
        [[scale, 0, (scale - 1) / 2], [0, scale, (scale - 1) / 2], [0, 0, 1.0]]
    )
    W = np.linalg.inv(T) @ H @ T

    def warp(z):
        return cv.warpPerspective(z, W, g.shape[::-1])

    valid = cv.erode(np.uint8((m > 0) & (warp(n) > 0)), np.ones((61, 61), np.uint8))
    valid &= np.uint8(cv.dilate(v, np.ones((7, 7), np.uint8)) > 0)

    def normalize(z):
        f = z.astype("f")
        return np.uint8(np.clip(128 + 2 * (f - cv.GaussianBlur(f, (0, 0), 8)), 0, 255))

    a, b = normalize(g), normalize(warp(j))
    p = cv.goodFeaturesToTrack(a, 650, 0.003, 24, mask=valid, blockSize=11)
    if p is None:
        return np.empty((0, 2), "f"), np.empty((0, 2), "f")
    p = p[:, 0]

    def flow(g, h, u):
        z, s, _ = cv.calcOpticalFlowPyrLK(
            g, h, u, None, winSize=(window, window), maxLevel=1, criteria=(3, 30, 0.01)
        )
        return z, s.ravel() > 0

    q, s = flow(a, b, p)
    back, r = flow(b, a, q)
    ok = (
        s
        & r
        & (np.linalg.norm(back - p, axis=1) < 0.65)
        & (np.linalg.norm(q - p, axis=1) < 10)
    )
    p, q = p[ok], q[ok]
    if len(p) < 4:
        return np.empty((0, 2), "f"), np.empty((0, 2), "f")
    dy, dx = np.mgrid[-12:13, -12:13]

    def patches(z, x):
        coords = np.float32(x[:, None, :] + np.stack([dx.ravel(), dy.ravel()], 1))
        vals = cv.remap(z, coords, None, cv.INTER_LINEAR).astype("f")
        vals -= vals.mean(1, keepdims=True)
        return vals / np.maximum(1, np.linalg.norm(vals, axis=1, keepdims=True))

    ok = (patches(a, p) * patches(b, q)).sum(1) > 0.75
    return (p[ok] + 0.5) * scale - 0.5, project(
        (q[ok] + 0.5) * scale - 0.5, np.linalg.inv(H)
    )


def field(x, y, H, sigma):
    # Inverse residual field: reference -> PN49 aligned coordinates (original pixels).
    d = project(y, H) - x
    cy, cx = np.mgrid[0:2921:20, 0:2921:20]
    p = np.float32(np.stack([cx, cy], -1).reshape(-1, 2))
    weights = np.exp(
        -((p[:, 0, None] - x[:, 0]) ** 2 + (p[:, 1, None] - x[:, 1]) ** 2)
        / (2 * sigma * sigma)
    )
    w = np.ones(len(x), "f")
    for i in range(3):
        a = weights * w
        z = ((a @ d) / (a.sum(1, keepdims=True) + 0.6)).reshape(*cx.shape, 2)
        w = 1 / np.sqrt(1 + (np.linalg.norm(sample(z, x) - d, axis=1) / 2) ** 2)
    return z


def sample(z, x):
    return cv.remap(
        z,
        np.float32(x[:, None, :] / 20),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )[:, 0]


def forward(z, p):
    q = p.copy()
    for _ in range(8):
        q = p - sample(z, q)
    if not (np.max(abs(q + sample(z, q) - p)) < 0.02):
        raise ValueError("Residual inversion failed")
    return q


def render(z, H, b):
    yy, xx = np.mgrid[: b.shape[0], : b.shape[1]].astype("f")
    uv = np.stack([xx, yy], -1)
    src = cv.perspectiveTransform(
        uv + cv.remap(z, uv / 20, None, cv.INTER_LINEAR), np.linalg.inv(H)
    )
    return cv.remap(b, src, None, cv.INTER_LINEAR)
