# ruff: noqa
"""分析 train/points 的 GT 控制点规律（相对 B20 骨架 / 分叉 / 我们的 v23 交叉点）。"""
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import main  # noqa: E402
import feature_extraction as fe  # noqa: E402
from segmentation import segment  # noqa: E402

OUT = ROOT / "reports" / "助教控制点GT"
PAIRS = sorted(p.stem[:-2] for p in (ROOT / "train" / "images").glob("*_1.jpg"))
SCALE = 2912.0 / 1200.0

rows = []
for key in PAIRS:
    gt = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")
    for ci, (tag, xcol) in enumerate((("image_1", 0), ("image_2", 2))):
        img = main.read_image(ROOT / "train" / "images" / f"{key}_{ci + 1}.jpg")
        gray, mask = main.preprocess(img)
        vessels, skeleton = segment(gray, mask, "B20")
        skb = (skeleton > 0); vsb = (vessels > 0)
        skpts = np.argwhere(skb)[:, ::-1].astype(np.float32)       # (x,y)
        sktree = cKDTree(skpts)
        deg = np.rint(cv.filter2D(skb.astype(np.float32), -1, np.ones((3, 3), np.float32))).astype(int) - skb
        dt = cv.distanceTransform(vsb.astype(np.uint8), cv.DIST_L2, 5)
        dvv = cv.distanceTransform((~vsb).astype(np.uint8), cv.DIST_L2, 5)
        # v23 candidate feature points (already all filters/dedup)
        xy, _ = main.extract(img, False)
        qf = (xy + 0.5) / SCALE - 0.5
        ftree = cKDTree(qf)
        q = (gt[:, xcol:xcol + 2] + 0.5) / SCALE - 0.5
        dsk, isk = sktree.query(q)            # nearest skeleton pixel
        df, _if = ftree.query(q)
        for i in range(len(q)):
            sx, sy = skpts[isk[i]]
            sx, sy = int(sx), int(sy)
            rows.append({
                "pair": key, "image": ci + 1, "id": i + 1,
                "x1200": round(float(q[i, 0]), 2), "y1200": round(float(q[i, 1]), 2),
                "r": round(float(np.hypot(q[i, 0] - 600, q[i, 1] - 600)), 1),
                "d_skel": round(float(dsk[i]), 2),
                "skel_deg": int(deg[sy, sx]),
                "arms8_at_nn": int(fe._arms(skeleton, sx, sy, 8)),
                "d_vessel": round(float(dvv[int(np.clip(round(q[i, 1]), 0, 1199)), int(np.clip(round(q[i, 0]), 0, 1199))]), 2),
                "dt_at_nn": round(float(dt[sy, sx]), 2),
                "d_feature": round(float(df[i]), 2),
            })
        print(key, tag, "done", flush=True)

with (OUT / "gt_patterns.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

n = len(rows)
dsk = np.array([r["d_skel"] for r in rows]); df = np.array([r["d_feature"] for r in rows])
r = np.array([r["r"] for r in rows]); deg = np.array([r["skel_deg"] for r in rows])
arms = np.array([r["arms8_at_nn"] for r in rows]); dtv = np.array([r["dt_at_nn"] for r in rows])
print("\n=== GT 规律 ===")
print("n", n)
print("r bins (0-150,150-300,300-450,450-600):", [int(((r >= a) & (r < b)).sum()) for a, b in ((0, 150), (150, 300), (300, 450), (450, 600))])
print("near center r<300:", int((r < 300).sum()), " peripheral >=300:", int((r >= 300).sum()))
print("skeleton deg at nearest skeleton pixel:", Counter(deg.tolist()).most_common(10))
print("arms8 at nearest skeleton pixel:", Counter(arms.tolist()).most_common(12))
print("d_skel:", np.percentile(dsk, [0, 25, 50, 75, 90, 95, 99, 100]).round(1).tolist())
print("d_feature:", np.percentile(df, [0, 25, 50, 75, 90, 95, 99, 100]).round(1).tolist())
for t in (5, 10, 20, 30, 50, 100):
    print(f"d_feature <= {t}: {int((df <= t).sum())} ({100*(df<=t).mean():.1f}%)")
print("dt at nearest skeleton:", np.percentile(dtv, [0, 25, 50, 75, 90, 100]).round(1).tolist())
print("GT at skeleton deg>=3:", int((deg >= 3).sum()), " / on junction-ish arms8>=3:", int((arms >= 3).sum()))
print("d_skel <= 2:", int((dsk <= 2).sum()), "<=5:", int((dsk <= 5).sum()), "<=10:", int((dsk <= 10).sum()))
# by pair: number of GT within 20 px of a v23 feature
for key in PAIRS:
    xx = [r for r in rows if r["pair"] == key]
    f = sum(1 for t in xx if t["d_feature"] <= 20)
    j = sum(1 for t in xx if t["skel_deg"] >= 3)
    print(f"{key}: GT within20px of v23={f}/20; near skeleton junction deg>=3: {j}/20; median d_feature {np.median([t['d_feature'] for t in xx]):.1f}")
