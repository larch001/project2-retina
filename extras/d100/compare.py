import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import residual as d
from pn49 import pn49
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo"))
import main as team


def extract(im, folder, i):
    g, m = team.preprocess(im)
    v, s = team.segment(g, m, method="B20")
    for name, z in zip(("gray", "mask", "vessels", "skeleton"), (g, m, v, s)):
        team.write_image(folder / f"{i}_{name}.png", z)
    return g, m, v, team.features_with_skeleton(g, m, im.shape, s, v)


def small(im):
    return cv.resize(im[:, :, 1], (512, 512), interpolation=cv.INTER_AREA)


def run(job):
    args, k = job
    cv.setNumThreads(1)
    folder = args.out / k
    folder.mkdir()
    rows = []

    def save(name, image, pts, H, **extra):
        np.savez(folder / f"{name}.npz", H=H, inliers=pts, **extra)
        team.write_image(folder / f"{name}.jpg", image)
        err = ""
        if args.evaluate:
            gt = np.loadtxt(args.data / "points" / f"control_points_{k}.txt", ndmin=2)
            p = d.project(gt[:, 2:].copy(), H)
            if "field" in extra:
                p = d.forward(extra["field"], p)
            err = np.linalg.norm(p - gt[:, :2], axis=1).mean()
        rows.append(
            [
                k,
                name,
                len(x),
                len(pts),
                len(extra.get("anchors_a", [])),
                err,
                structural_similarity(small(a), small(image)),
                "ok",
            ]
        )

    try:
        a, b = [team.read_image(args.data / "images" / f"{k}_{i}.jpg") for i in (1, 2)]
        if a.shape != b.shape or a.shape != (2912, 2912, 3):
            raise ValueError("Expected 2912x2912 images")
        g, m, v, f = extract(a, folder, 1)
        j, n, _, h = extract(b, folder, 2)
        x, y = team.match(*f, *h)
        if args.mode in ("all", "baseline"):
            save("baseline", *team.register(a, b, x, y))
        if args.mode != "baseline":
            xx, yy = pn49(g, j, x, y, a.shape)
            warp, pts, H = team.register(a, b, xx, yy)
            if args.mode != "d100":
                save("pn49", warp, pts, H)
            if args.mode != "pn49":
                u, w = d.anchors(g, j, v, m, n, H, a.shape[1] / 1200, 61)
                if not len(u):
                    raise ValueError("No valid D100 anchors")
                field = d.field(u, w, H, 100)
                save(
                    "d100",
                    d.render(field, H, b),
                    pts,
                    H,
                    field=field,
                    anchors_a=u,
                    anchors_b=w,
                )
    except (cv.error, ValueError, OSError, RuntimeError, np.linalg.LinAlgError) as exc:
        rows.append([k, "failed", "", "", "", "", "", str(exc)])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--mode", choices=["all", "baseline", "pn49", "d100"], default="all"
    )
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    keys = sorted(p.stem[:-2] for p in (args.data / "images").glob("*_1.jpg"))
    if not keys:
        parser.error("No *_1.jpg images")
    args.out.mkdir(parents=True)
    failed = False
    with (
        (args.out / "results.csv").open("w", newline="", encoding="utf-8") as stream,
        ProcessPoolExecutor(args.workers) as pool,
    ):
        writer = csv.writer(stream)
        writer.writerow(
            [
                "pair",
                "method",
                "matches",
                "inliers",
                "anchors",
                "error_px",
                "ssim",
                "status",
            ]
        )
        for rows in pool.map(run, ((args, k) for k in keys)):
            writer.writerows(rows)
            stream.flush()
            if rows[-1][1] == "failed":
                print(rows[-1])
                failed = True
    if failed:
        raise SystemExit("See results.csv for failures")


if __name__ == "__main__":
    main()
