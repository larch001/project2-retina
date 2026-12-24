"""Run from the repository root with uv run python run_b.py all."""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path("demo").resolve()))

from feature_extraction import features_with_skeleton
from main import read_image, write_image
from matching import match
from preprocessing import preprocess
from registration import register
from segmentation import METHODS, segment


def small(image):
    return cv.resize(image[:, :, 1], (512, 512), interpolation=cv.INTER_AREA)


def pair(job):
    key, names, folder, preview = job
    cv.setNumThreads(1)
    a, b = [read_image(Path(f"train/images/{key}_{i}.jpg")) for i in (1, 2)]
    g = np.loadtxt(f"train/points/control_points_{key}.txt")
    inputs = [preprocess(im) for im in (a, b)]
    rows = []
    for name in names:
        try:
            extracted = []
            for i, (gray, mask) in enumerate(inputs):
                skeleton = None
                if name != "BASE":
                    vessels, skeleton = segment(gray, mask, method=name)
                    if preview and i == 0:
                        for label, data in [("vessels", vessels), ("skeleton", skeleton)]:
                            write_image(folder / f"{key}_{name}_{label}.png", data)
                extracted.append(features_with_skeleton(gray, mask, (a, b)[i].shape, skeleton))
            out, pts, h = register(a, b, *match(*extracted[0], *extracted[1]))
            mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), h)[:, 0]
            err = np.linalg.norm(mapped - g[:, :2], axis=1).mean()
            rows.append([name, key, len(pts), err, structural_similarity(small(a), small(out)), ""])
        except Exception as exc:
            rows.append([name, key, "", "", "", repr(exc)])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", nargs="?", type=str.upper, choices=[*METHODS, "BASE", "ALL"])
    parser.add_argument("--pair", type=str.upper)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    chosen = args.method or input("BASE/A/B/C/D/E/F/G/H/I/J/ALL: ").strip().upper()
    if chosen not in [*METHODS, "BASE", "ALL"]:
        parser.error("Choose BASE, A-J or ALL")
    names = ["BASE", *sorted(METHODS)] if chosen == "ALL" else [chosen]
    keys = sorted(p.stem[:-2] for p in Path("train/images").glob("*_1.jpg"))
    if not keys or (args.pair and args.pair not in keys):
        parser.error("Check train/images and --pair")
    if args.pair:
        keys = [args.pair]
    folder = Path("results/module_b/fusion") / (args.pair or "full") / chosen
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(k, names, folder, k == keys[0]) for k in keys]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for group in pool.map(pair, jobs) for r in group]
    with (folder / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "pair", "inliers", "after_px", "ssim_after", "error"])
        writer.writerows(rows)
    for name in names:
        ok = [r[2:5] for r in rows if r[0] == name and not r[-1]]
        print(name, len(ok), "/", len(keys), np.mean(ok, axis=0) if ok else "FAILED")
    print(folder)
    if any(row[-1] for row in rows):
        raise SystemExit("Failed pairs: see scores.csv")


if __name__ == "__main__":
    main()
