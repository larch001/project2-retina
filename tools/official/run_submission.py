# -*- coding: utf-8 -*-
"""Project 2 submission entry (fast version: one feature pass, half-resolution detection).

Usage:
    python run_submission.py --input-dir demo/images --output-dir demo

Reads every <id>_1.(jpg|png) / <id>_2.(jpg|png) pair in --input-dir and writes
    <output-dir>/points/control_points_<id>.txt     4 columns: x_fixed y_fixed x_moving y_moving
    <output-dir>/registred_images/<id>_2.<ext>      moving image warped into the fixed frame
    <output-dir>/run_log.json                       per-pair diagnostics

Pipeline: green channel -> CLAHE -> SIFT (at --scale) -> ratio + cross-check matching
-> RANSAC similarity -> [fallback] affine -> [fallback] ORB -> [fallback] phase correlation
-> warp at full resolution.
"""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import exposure
from skimage.feature import ORB, SIFT, match_descriptors
from skimage.measure import ransac
from skimage.registration import phase_cross_correlation
from skimage.transform import AffineTransform, SimilarityTransform, resize, warp

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
MAX_POINTS = 10          # training files contain exactly 10 rows
RANSAC_PX = 2.0          # inliers threshold, in detection-scale pixels


# ----------------------------------------------------------------------------- io
def find_pairs(input_dir):
    files = {}
    for f in sorted(os.listdir(input_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in EXTS:
            continue
        if stem.endswith("_1"):
            files.setdefault(stem[:-2], {})["fixed"] = f
        elif stem.endswith("_2"):
            files.setdefault(stem[:-2], {})["moving"] = f
    return {k: v for k, v in files.items() if "fixed" in v and "moving" in v}


def load_green(path, scale):
    img = np.asarray(Image.open(path).convert("RGB"))
    g = img[:, :, 1].astype(np.float32)
    if scale != 1.0:
        g = resize(g, (int(round(g.shape[0] * scale)), int(round(g.shape[1] * scale))),
                   anti_aliasing=True, preserve_range=True).astype(np.float32)
    return img, g


def prepare(g):
    """CLAHE on the green channel: vessels/optic disc get equal weight across the retina."""
    g = g / max(1.0, float(g.max()))
    return exposure.equalize_adapthist(g, clip_limit=0.02).astype(np.float32)


# ------------------------------------------------------------------------- features
def sift_features(g, nfeatures=4000):
    s = SIFT()
    s.detect_and_extract(g)
    kp, desc, sc = s.keypoints.astype(np.float64), s.descriptors, s.scales
    if len(kp) > nfeatures:
        idx = np.argsort(sc)[::-1][:nfeatures]
        kp, desc = kp[idx], desc[idx]
    return kp, desc


def orb_features(g, nfeatures=4000):
    o = ORB(n_keypoints=nfeatures, fast_threshold=0.05, harris_k=0.04)
    o.detect_and_extract(g)
    return o.keypoints.astype(np.float64), o.descriptors


def estimate(kp_f, kp_m, d_f, d_m, model="similarity"):
    """Return (T, n_matches, n_inliers, src_inlier, dst_inlier) in detection coordinates."""
    if len(kp_f) < 4 or len(kp_m) < 4:
        return None, 0, 0, None, None
    matches = match_descriptors(d_f, d_m, cross_check=True, max_ratio=0.8)
    if len(matches) < 4:
        return None, len(matches), 0, None, None
    src, dst = kp_m[matches[:, 1]], kp_f[matches[:, 0]]
    cls = SimilarityTransform if model == "similarity" else AffineTransform
    try:
        T, inl = ransac((src, dst), cls, min_samples=2 if model == "similarity" else 3,
                        residual_threshold=RANSAC_PX, max_trials=3000, rng=0)
    except Exception:
        return None, len(matches), 0, None, None
    if T is None or inl is None or int(inl.sum()) < 8:
        return None, len(matches), int(inl.sum()) if inl is not None else 0, None, None
    return T, len(matches), int(inl.sum()), src[inl], dst[inl]


def fallback_translation(gf, gm):
    ef = ndi.gaussian_gradient_magnitude(gf, 2)
    em = ndi.gaussian_gradient_magnitude(gm, 2)
    shift, _, _ = phase_cross_correlation(ef, em, upsample_factor=10)
    return SimilarityTransform(translation=(-shift[1], -shift[0]))


def spread_points(pts, n):
    """Farthest-point sampling: reported pairs should cover the whole retina, not one corner."""
    if len(pts) <= n:
        return np.arange(len(pts))
    sel = [int(np.argmin(np.linalg.norm(pts - pts.mean(0), axis=1)))]
    d = np.linalg.norm(pts - pts[sel[0]], axis=1)
    while len(sel) < n:
        i = int(np.argmax(d))
        if d[i] <= 1e-9:
            break
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return np.array(sel)


def estimate_pair(fixed_path, moving_path, scale):
    img_f, gf0 = load_green(fixed_path, scale)
    img_m, gm0 = load_green(moving_path, scale)
    gf, gm = prepare(gf0), prepare(gm0)
    info = {}

    kp_f, d_f = sift_features(gf)
    kp_m, d_m = sift_features(gm)
    T, nm, ni, src, dst = estimate(kp_f, kp_m, d_f, d_m, "similarity")
    method = "SIFT+similarity"

    if T is None:
        T, nm, ni, src, dst = estimate(kp_f, kp_m, d_f, d_m, "affine")
        method = "SIFT+affine"
    if T is None:
        kp_f, d_f = orb_features(gf)
        kp_m, d_m = orb_features(gm)
        T, nm, ni, src, dst = estimate(kp_f, kp_m, d_f, d_m, "similarity")
        method = "ORB+similarity"
    if T is None:
        T = fallback_translation(gf, gm)
        method = "phase-correlation"
        nm = ni = 0
        src = dst = None

    # report pairs in FULL-RESOLUTION (x, y) = (col, row), as in the training files
    if src is not None and len(src):
        order = spread_points(dst, MAX_POINTS)
        s, d_ = src[order] / scale, dst[order] / scale
        pairs = np.c_[d_[:, 1], d_[:, 0], s[:, 1], s[:, 0]]
    else:
        pairs = np.zeros((0, 4))

    # the linear part is scale-invariant; only the translation must be divided by --scale
    P = T.params.copy()
    P[:2, 2] /= scale
    T_full = SimilarityTransform(matrix=P) if isinstance(T, SimilarityTransform) else \
        AffineTransform(matrix=P)
    warped = np.stack([warp(img_m[:, :, c].astype(np.float32), inverse_map=T_full.inverse,
                            output_shape=img_f.shape[:2], preserve_range=True, order=1)
                       for c in range(3)], axis=-1)
    warped = np.clip(warped, 0, 255).astype(np.uint8)

    info.update(method=method, matches=int(nm), inliers=int(ni), scale=scale,
                transform=np.round(P, 6).tolist())
    return pairs, warped, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--scale", type=float, default=0.5, help="detection scale (0.5 = half res)")
    args = ap.parse_args()

    pairs = find_pairs(args.input_dir)
    if not pairs:
        raise SystemExit("no <id>_1/_2 pairs found in %s" % args.input_dir)
    pts_dir = os.path.join(args.output_dir, "points")
    reg_dir = os.path.join(args.output_dir, "registred_images")
    os.makedirs(pts_dir, exist_ok=True)
    os.makedirs(reg_dir, exist_ok=True)

    log, t_all = {}, time.time()
    for pid in sorted(pairs):
        t0 = time.time()
        fpath = os.path.join(args.input_dir, pairs[pid]["fixed"])
        mpath = os.path.join(args.input_dir, pairs[pid]["moving"])
        try:
            pts, warped, info = estimate_pair(fpath, mpath, args.scale)
            np.savetxt(os.path.join(pts_dir, "control_points_%s.txt" % pid), pts, fmt="%.3f")
            Image.fromarray(warped).save(os.path.join(reg_dir, pairs[pid]["moving"]))
            info.update(points=int(len(pts)), seconds=round(time.time() - t0, 1))
            print("%-6s %-18s inliers=%-5d points=%-3d %.1fs"
                  % (pid, info["method"], info["inliers"], len(pts), info["seconds"]), flush=True)
        except Exception as e:      # never crash the batch
            info = {"error": repr(e)}
            print("%-6s FAILED: %r" % (pid, e), flush=True)
        log[pid] = info

    with open(os.path.join(args.output_dir, "run_log.json"), "w", encoding="utf-8") as f:
        json.dump({"pairs": log, "total_seconds": round(time.time() - t_all, 1)}, f,
                  indent=2, ensure_ascii=False)
    print("done: %d pairs in %.1fs -> %s" % (len(pairs), time.time() - t_all, args.output_dir))


if __name__ == "__main__":
    main()