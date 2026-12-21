# -*- coding: utf-8 -*-
"""Evaluate the submission pipeline on the 20 training pairs (TRE + SSIM), with timing."""
import os
import sys
import time

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize, warp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_submission import estimate_pair, load_green, prepare

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train")
IMG, PTS = os.path.join(ROOT, "images"), os.path.join(ROOT, "points")
SCALE = float(os.environ.get("SCALE", "0.5"))


def fov(g):
    from scipy import ndimage as ndi
    m = g > max(8.0, np.percentile(g, 20))
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return m


def main():
    names = sorted(f.replace("control_points_", "").replace(".txt", "") for f in os.listdir(PTS))
    rows = []
    for k, name in enumerate(names, 1):
        t0 = time.time()
        fpath = os.path.join(IMG, name + "_1.jpg")
        mpath = os.path.join(IMG, name + "_2.jpg")
        pts, warped, info = estimate_pair(fpath, mpath, SCALE)
        t_det = time.time() - t0

        gt = np.loadtxt(os.path.join(PTS, "control_points_%s.txt" % name))
        moving_gt = np.c_[gt[:, 3], gt[:, 2]]
        fixed_gt = np.c_[gt[:, 1], gt[:, 0]]
        P = np.array(info["transform"])
        pred = (P[:2, :2] @ moving_gt.T).T + P[:2, 2]
        d = np.linalg.norm(pred - fixed_gt, axis=1)
        d_id = np.linalg.norm(moving_gt - fixed_gt, axis=1).mean()

        # SSIM at detection scale inside the overlap: the matrix P is in FULL-RES
        # coordinates, so its translation must be multiplied by SCALE before warping
        # the downscaled image (the linear part is scale-invariant).
        _, gf = load_green(fpath, SCALE)
        _, gm = load_green(mpath, SCALE)
        from skimage.transform import SimilarityTransform
        Ps = P.copy()
        Ps[:2, 2] *= SCALE
        T = SimilarityTransform(matrix=Ps)
        wm = warp(gm, inverse_map=T.inverse, output_shape=gf.shape, preserve_range=True, order=1)
        mf, mm = fov(gf), warp(fov(gm).astype(np.float32), inverse_map=T.inverse,
                              output_shape=gf.shape, preserve_range=True) > 0.5
        ov = mf & mm
        ys, xs = np.where(ov)
        rng = float(gf.max() - gf.min()) or 1.0
        if len(ys) > 100:
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            s_ours = ssim(gf[y0:y1, x0:x1], wm[y0:y1, x0:x1], data_range=rng)
            s_id = ssim(gf[y0:y1, x0:x1], gm[y0:y1, x0:x1], data_range=rng)
        else:
            s_ours = s_id = np.nan

        rows.append([d.mean(), d.max(), d_id, s_id, s_ours, t_det])
        print("%2d/%2d %-4s %-16s in=%-4d TRE=%5.2f (id %4.1f) max=%5.1f SSIM %.3f->%.3f %.0fs"
              % (k, len(names), name, info["method"], info["inliers"], d.mean(), d_id,
                 d.max(), s_id, s_ours, t_det), flush=True)

    a = np.array(rows, dtype=float)
    print("\n===== %d pairs, detection scale %.2f =====" % (len(a), SCALE))
    print("TRE  : identity %.2f px | ours median %.2f / mean %.2f / p90 %.2f / max %.2f px"
          % (a[:, 2].mean(), np.median(a[:, 0]), a[:, 0].mean(),
             np.percentile(a[:, 0], 90), a[:, 1].max()))
    print("SSIM : identity %.3f | ours median %.3f / min %.3f"
          % (np.nanmean(a[:, 3]), np.nanmedian(a[:, 4]), np.nanmin(a[:, 4])))
    print("time : median %.0fs per pair, total %.1f min" % (np.median(a[:, 5]), a[:, 5].sum() / 60))


if __name__ == "__main__":
    main()