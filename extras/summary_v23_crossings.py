# ruff: noqa
"""v23 交叉点/其它点 汇总：每对图点数、X/Y/其它、是否在骨架/血管上、径向分布。"""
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
        vessels, skeleton = segment(gray, mask, "B20")
        xy, _ = main.extract(img, False)
        q = (xy + 0.5) / SCALE - 0.5
        arms = np.array([fe._arms(skeleton, int(round(x)), int(round(y))) for x, y in q])
        onskel = sum(1 for x, y in q if skeleton[int(round(y)), int(round(x))] > 0)
        onves = sum(1 for x, y in q if vessels[int(round(y)), int(round(x))] > 0)
        rad = np.hypot(q[:, 0] - 600, q[:, 1] - 600)
        center = int(((rad >= 0) & (rad < 300)).sum())
        rec += [len(xy), int((arms == 4).sum()), int((arms == 3).sum()),
                int(((arms != 3) & (arms != 4)).sum()), onskel, onves, center]
    rows.append(rec)

with (ROOT / "reports" / "v23_crossings_summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair", "n1", "X1", "Y1", "other1", "on_skel1", "on_ves1", "center1",
                "n2", "X2", "Y2", "other2", "on_skel2", "on_ves2", "center2"])
    w.writerows(rows)

n = sum(r[1] + r[8] for r in rows)
print("points", n,
      "X", sum(r[2] + r[9] for r in rows),
      "Y", sum(r[3] + r[10] for r in rows),
      "other", sum(r[4] + r[11] for r in rows),
      "on_skel", sum(r[5] + r[12] for r in rows),
      "on_ves", sum(r[6] + r[13] for r in rows))
print("center(<300px) per image:", [r[7] for r in rows][:5], "...")








