"""Run from root with uv run python extras/robustness_eval.py."""

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import main  # noqa: E402

OUT = ROOT / "reports"
conditions = [
    "baseline",
    "rot -3",
    "rot -1",
    "rot +1",
    "rot +3",
    "scale 0.98",
    "scale 1.02",
    "gain 0.8",
    "gain 1.2",
    "offset -20",
    "offset +20",
]


def run(p):
    cv.setNumThreads(1)
    key = p.stem[:-2]
    a, b = [main.read_image(p.with_name(f"{key}_{j}.jpg")) for j in (1, 2)]
    gt = np.loadtxt(ROOT / f"train/points/control_points_{key}.txt")
    h, w = b.shape[:2]
    rows = []
    for label in conditions:
        pts = gt[:, 2:].copy()
        x = b
        if label != "baseline":
            mode, value = label.split()
            v = float(value)
            if mode in ("rot", "scale"):
                M = cv.getRotationMatrix2D(
                    ((w - 1) / 2, (h - 1) / 2), v if mode == "rot" else 0, v if mode == "scale" else 1
                )
                x = cv.warpAffine(b, M, (w, h))
                pts = cv.transform(pts[:, None, :], M)[:, 0]
            elif mode == "gain":
                x = cv.convertScaleAbs(b, alpha=v)
            else:
                x = cv.convertScaleAbs(b, beta=v)
        _, _, H = main.process(a, x)
        diff = cv.perspectiveTransform(pts[:, None, :], H)[:, 0] - gt[:, :2]
        rows.append((key, label, np.linalg.norm(diff, axis=1).mean()))
    return rows


if __name__ == "__main__" and "--plot-only" not in sys.argv:
    start = time.perf_counter()
    paths = sorted((ROOT / "train/images").glob("*_1.jpg"))
    assert len(paths) == 20
    with ProcessPoolExecutor(6) as pool, open(OUT / "robustness.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["pair", "condition", "after_px"])
        rows = []
        for batch in pool.map(run, paths):
            wr.writerows(batch)
            rows.extend(batch)
            f.flush()
    print(time.perf_counter() - start, flush=True)
if __name__ == "__main__":
    with open(OUT / "robustness.csv") as f:
        rows = [(r["pair"], r["condition"], float(r["after_px"])) for r in csv.DictReader(f)]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = [np.mean([r[2] for r in rows if r[1] == k]) for k in conditions]
    print(y)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [4, 1]})
    for ax, labels, values in zip(axes, [conditions[:-2], conditions[-2:]], [y[:-2], y[-2:]]):
        ax.plot(labels, values, "o-", color="#057870")
        ax.axhline(y[0], ls="--", color="gray")
        for i, v in enumerate(values):
            ax.annotate(f"{v:.3f}", (i, v), xytext=(0, 8), textcoords="offset points", ha="center")
        ax.margins(y=0.25, x=0.12)
        ax.tick_params(axis="x", rotation=25)
    axes[0].set(
        ylabel="Mean control point error (px)", title="Rotation, scale and brightness gain | 20 pairs"
    )
    axes[1].set_title("Absolute offsets (px error)")
    fig.tight_layout()
    fig.savefig(OUT / "robustness.png", dpi=170)
