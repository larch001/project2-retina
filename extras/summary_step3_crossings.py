# ruff: noqa
"""汇总 ③ 交叉点：每对图的点数 / X交叉(4臂) / Y分叉(3臂) / 是否都在骨架上。"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import main  # noqa: E402
import feature_extraction as fe  # noqa: E402
from segmentation import segment  # noqa: E402

PAIRS = sorted(p.stem[:-2] for p in (ROOT / "train" / "images").glob("*_1.jpg"))
SCALE = 2912.0 / 1200.0

rows = []
for key in PAIRS:
    rec = [key]
    for j in (1, 2):
        img = main.read_image(ROOT / "train" / "images" / f"{key}_{j}.jpg")
        gray, mask = main.preprocess(img)
        vessels, skeleton = segment(gray, mask)
        xy, _ = main.extract(img, False)
        q = (xy + 0.5) / SCALE - 0.5
        arms = np.array([fe._arms(skeleton, int(round(x)), int(round(y))) for x, y in q])
        onskel = sum(1 for x, y in q if skeleton[int(round(y)), int(round(x))] > 0)
        onves = sum(1 for x, y in q if vessels[int(round(y)), int(round(x))] > 0)
        rec += [len(xy), int((arms == 4).sum()), int((arms == 3).sum()), onskel, onves]
    rows.append(rec)

with (ROOT / "reports" / "step3_crossings_summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair", "n1", "X1", "Y1", "on_skel1", "on_ves1", "n2", "X2", "Y2", "on_skel2", "on_ves2"])
    w.writerows(rows)

tot = sum(r[1] + r[6] for r in rows)
tot_skel = sum(r[4] + r[9] for r in rows)
tot_ves = sum(r[5] + r[10] for r in rows)
print(f"total points={tot}  on_skeleton={tot_skel}  on_vessels={tot_ves}")
print(f"X(4-arm)={sum(r[2]+r[7] for r in rows)}  Y(3-arm)={sum(r[3]+r[8] for r in rows)}")
for r in rows:
    print(f"{r[0]}: img1={r[1]}pts (X{r[2]}/Y{r[3]}) img2={r[6]}pts (X{r[7]}/Y{r[8]}) on_skel {r[4]}/{r[9]}")