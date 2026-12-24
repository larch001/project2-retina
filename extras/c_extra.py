import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))

import csv
import time
from concurrent.futures import ProcessPoolExecutor

import cv2 as cv
import feature_extraction as fe  # noqa: E402
import numpy as np
from preprocessing import preprocess  # noqa: E402
from robustness_eval import OUT, ROOT, main  # noqa: E402
from segmentation import segment  # noqa: E402


def prune(s):
    b = (s > 0).astype(np.uint8)
    degree = cv.filter2D(b, -1, np.ones((3, 3), np.uint8)) - b
    out = s.copy()
    for y, x in zip(*np.where((b > 0) & (degree == 1))):
        path = [(y, x)]
        for _ in range(5):
            y, x = path[-1]
            if min(y, x) < 1 or y >= b.shape[0] - 1 or x >= b.shape[1] - 1:
                break
            ns = [
                (y + i - 1, x + j - 1)
                for i, j in zip(*np.nonzero(b[y - 1 : y + 2, x - 1 : x + 2]))
                if (y + i - 1, x + j - 1) not in path
            ]
            if len(ns) != 1:
                break
            if degree[ns[0]] >= 3:
                for pt in path:
                    out[pt] = 0
                break
            path.append(ns[0])
    return out


def run(p):
    cv.setNumThreads(1)
    k = p.stem[:-2]
    a, b = [main.read_image(p.with_name(f"{k}_{j}.jpg")) for j in (1, 2)]
    gt = np.loadtxt(ROOT / f"train/points/control_points_{k}.txt")
    rows = []
    for mode in ["baseline", "prune5", "crossing"]:
        start = time.perf_counter()
        ft = []
        for im in [a, b]:
            g, m = preprocess(im)
            sk = segment(g, m)[1]
            if mode == "prune5":
                sk = prune(sk)
            if mode == "crossing":
                z = np.pad(sk > 0, 1)
                ns = [
                    z[1 + i : 1 + i + len(sk), 1 + j : 1 + j + len(sk)]
                    for i, j in [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
                ]
                cn = sum((a1 != b1).astype("uint8") for a1, b1 in zip(ns, ns[1:] + ns[:1]))
                # Suppress 4-way centers only when selecting anchors.
                old = fe._junctions
                fe._junctions = lambda s: [(x, y) for x, y in old(s) if cn[int(y), int(x)] != 8]
            try:
                ft.append(fe.features_with_skeleton(g, m, im.shape, sk))
            finally:
                if mode == "crossing":
                    fe._junctions = old
        _, pts, H = main.register(a, b, *main.match(*ft[0], *ft[1]))
        elapsed = time.perf_counter() - start
        err = np.linalg.norm(
            cv.perspectiveTransform(gt[:, None, 2:].copy(), H)[:, 0] - gt[:, :2], axis=1
        ).mean()
        rows.append([k, mode, err, len(ft[0][0]), len(ft[1][0]), elapsed, len(main.select_points(pts, H))])
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool, open(OUT / "C-extra.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow("pair mode after_px n1 n2 seconds output".split())
        for r in pool.map(run, sorted((ROOT / "train/images").glob("*_1.jpg"))):
            wr.writerows(r)
            f.flush()
