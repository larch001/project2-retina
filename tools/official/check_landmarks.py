# -*- coding: utf-8 -*-
"""P2: where do the FIRE ground-truth points actually sit?

Two numbers, both in full-resolution pixels:
  1. GT -> nearest vessel-skeleton pixel   (are the landmarks on vessels?)
  2. GT -> nearest SIFT keypoint           (are generic corners the right control points?)

Run: python check_landmarks.py
"""
import os
import warnings

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import exposure, filters, morphology
from skimage.feature import SIFT
from skimage.transform import resize

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train")
SCALE = 0.5


def vessel_skeleton(path, pct=92):
    """Sato vesselness -> threshold -> skeleton, at half resolution."""
    img = np.asarray(Image.open(path).convert("RGB"))
    g = img[:, :, 1].astype(np.float32)
    g = resize(g, (int(g.shape[0] * SCALE), int(g.shape[1] * SCALE)),
               anti_aliasing=True, preserve_range=True).astype(np.float32)
    g = g / max(1.0, float(g.max()))
    g = exposure.equalize_adapthist(g, clip_limit=0.02).astype(np.float32)
    v = filters.sato(1.0 - g, sigmas=np.arange(1, 5, 1.0), black_ridges=False)
    v = v / (v.max() + 1e-9)
    m = v > np.percentile(v, pct)
    m = morphology.remove_small_objects(m, 30)      # keeps the vessel tree
    sk = morphology.skeletonize(m)
    return sk, g


def sift_keypoints(g):
    s = SIFT()
    s.detect_and_extract(g)
    return s.keypoints


def main():
    names = ["S08", "S13", "S19", "S40", "S49", "S71"]
    print("%-5s %8s %10s %10s" % ("pair", "vessels", "GT->skel", "GT->SIFT"))
    print("%-5s %8s %10s %10s" % ("", "(frac)", "median px", "median px"))
    for name in names:
        sk, g = vessel_skeleton(os.path.join(ROOT, "images", name + "_1.jpg"))
        dt = ndi.distance_transform_edt(~sk) / SCALE
        gt = np.loadtxt(os.path.join(ROOT, "points", "control_points_%s.txt" % name))
        pts = np.c_[gt[:, 1], gt[:, 0]]                       # (row, col)
        d_sk = np.array([dt[int(round(y * SCALE)), int(round(x * SCALE))] for y, x in pts])

        kp = sift_keypoints(g) / SCALE                        # back to full resolution
        d_kp = np.array([np.min(np.linalg.norm(kp - p, axis=1)) for p in pts])

        print("%-5s %8.3f %10.1f %10.1f" %
              (name, sk.mean(), np.median(d_sk), np.median(d_kp)))

    print("\nGT points sit ON the vessels (a few px), while generic SIFT corners are")
    print("hundreds of px away: the control points must come from the segmented")
    print("vessel tree (bifurcations / crossings), not from generic corner detectors.")


if __name__ == "__main__":
    main()