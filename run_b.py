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

import segmentation
from main import process, read_image, write_image
from preprocessing import preprocess
from segmentation import METHODS, segment


def small(image):
    return cv.resize(image[:, :, 1], (512, 512), interpolation=cv.INTER_AREA)


def pair(job):
    key, names, folder, preview = job
    cv.setNumThreads(1)
    a, b = [read_image(Path(f"train/images/{key}_{i}.jpg")) for i in (1, 2)]
    g = np.loadtxt(f"train/points/control_points_{key}.txt")
    rows = []
    for name in names:
        try:
            segmentation.ACTIVE_METHOD = name
            if preview and name != "BASE":
                gray, mask = preprocess(a)
                vessels, skeleton = segment(gray, mask)
                for label, data in [("vessels", vessels), ("skeleton", skeleton)]:
                    write_image(folder / f"{key}_{name}_{label}.png", data)
            out, pts, h = process(a, b, use_vessels=name != "BASE")
            mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), h)[:, 0]
            err = np.linalg.norm(mapped - g[:, :2], axis=1).mean()
            rows.append([name, key, len(pts), err, structural_similarity(small(a), small(out)), ""])
        except Exception as exc:
            rows.append([name, key, "", "", "", repr(exc)])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", nargs="?", type=str.upper, choices=[*METHODS, "ALL"])
    parser.add_argument("--pair", type=str.upper)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    chosen = args.method or input("A/B/C/D/E/F/G/H/I/J/ALL: ").strip().upper()
    if chosen not in [*METHODS, "ALL"]:
        parser.error("Choose A-J or ALL")
    names = ["BASE", *sorted(METHODS)] if chosen == "ALL" else [chosen]
    keys = sorted(p.stem[:-2] for p in Path("train/images").glob("*_1.jpg"))
    if not keys or (args.pair and args.pair not in keys):
        parser.error("Check train/images and --pair")
    if args.pair:
        keys = [args.pair]
    folder = Path("results/module_b/4226eb1") / (args.pair or "full") / chosen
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


if __name__ == "__main__":
    main()
