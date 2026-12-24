"""v12 点是否在 ② 的 skeleton 上：把 skeleton 直接叠到图上 + 局部放大，另存 verification CSV。"""
import sys
import csv
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import main  # noqa: E402
from segmentation import segment  # noqa: E402

OUT = ROOT / "reports" / "v12_skeleton_overlay"
PAIRS = sorted(p.stem[:-2] for p in (ROOT / "train" / "images").glob("*_1.jpg"))
SCALE = 1200.0 / 2912.0


def main_entry():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in PAIRS:
        a = main.read_image(ROOT / "train" / "images" / f"{key}_1.jpg")
        b = main.read_image(ROOT / "train" / "images" / f"{key}_2.jpg")
        ga, ma = main.preprocess(a)
        gb, mb = main.preprocess(b)
        va, ska = segment(ga, ma)
        vb, skb = segment(gb, mb)
        xa, _ = main.extract(a, False)
        xb, _ = main.extract(b, False)
        qa = (xa + 0.5) * SCALE - 0.5
        qb = (xb + 0.5) * SCALE - 0.5
        ok_a = ska[np.clip(np.round(qa[:, 1]).astype(int), 0, 1199),
                   np.clip(np.round(qa[:, 0]).astype(int), 0, 1199)] > 0
        ok_b = skb[np.clip(np.round(qb[:, 1]).astype(int), 0, 1199),
                   np.clip(np.round(qb[:, 0]).astype(int), 0, 1199)] > 0
        rows.append((key, len(xa), len(xb), int(ok_a.sum()), int(ok_b.sum())))
        print(key, len(xa), len(xb), ok_a.sum(), ok_b.sum(), flush=True)

        fig, axes = plt.subplots(2, 2, figsize=(15, 15))
        for col, (gray, sk, q) in enumerate(((ga, ska, qa), (gb, skb, qb))):
            rgb = cv.cvtColor(gray, cv.COLOR_GRAY2RGB).copy()
            rgb[sk > 0] = (0, 255, 255)          # ② 的 skeleton 直接画在图里（青色）
            ax = axes[0][col]
            ax.imshow(rgb)
            ax.scatter(q[:, 0], q[:, 1], s=70, facecolors="none", edgecolors="yellow", linewidths=1.5)
            ax.set_title(f"{key} image_{col+1}: cyan=skeleton, yellow=v12 points n={len(q)}")
            ax.axis("off")
            # zoom around point 0 and 1
            if len(q) >= 2:
                cx, cy = int(q[0, 0]), int(q[0, 1])
                x0, x1 = max(0, cx - 110), min(1200, cx + 110)
                y0, y1 = max(0, cy - 110), min(1200, cy + 110)
                ax2 = axes[1][col]
                ax2.imshow(rgb[y0:y1, x0:x1])
                ax2.scatter(q[:, 0] - x0, q[:, 1] - y0, s=40, facecolors="none", edgecolors="yellow", linewidths=1.2)
                ax2.set_title(f"zoom 220x220 around point #0 (coord {cx},{cy})")
                ax2.axis("off")
        fig.suptitle(f"v12 overlay on ② skeleton | {key} | on-skeleton: A {ok_a.sum()}/{len(xa)}  B {ok_b.sum()}/{len(xb)}", fontsize=12)
        fig.tight_layout()
        fig.savefig(OUT / f"{key}_overlay.jpg", dpi=95)
        plt.close(fig)

    with (OUT / "check.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair", "n1", "n2", "on_skel_1", "on_skel_2"])
        w.writerows(rows)


if __name__ == "__main__":
    main_entry()
