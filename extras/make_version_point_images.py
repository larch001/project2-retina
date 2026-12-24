"""为已记录的版本 v6 / v7 / v8 生成 20 对"点画在图上"的直接可看图（JPG）。

输出：reports/versions/<版本>/<配对>.jpg
  - 绿色 = SIFT 关键点
  - 红色 = 血管分叉点
标题里写清点数 + 版本配置。
"""
import sys
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import main  # noqa: E402
import feature_extraction as fe  # noqa: E402
from segmentation import segment  # noqa: E402

OUT = ROOT / "reports" / "versions"
PAIRS = sorted(p.stem[:-2] for p in (ROOT / "train" / "images").glob("*_1.jpg"))

VERSIONS = {
    "v6_SIFT4000_dedup10": dict(nf=4000, dedup=10, merge=False),
    "v7_SIFT6000_dedup6": dict(nf=6000, dedup=6, merge=False),
    "v8_SIFT6000_dedup6_merge4": dict(nf=6000, dedup=6, merge=True),
}


def main_entry():
    for vname, cfg in VERSIONS.items():
        outdir = OUT / vname
        outdir.mkdir(parents=True, exist_ok=True)
        for pair in PAIRS:
            img = main.read_image(ROOT / "train" / "images" / f"{pair}_1.jpg")
            gray, mask = main.preprocess(img)
            sift = cv.SIFT_create(nfeatures=cfg["nf"])
            kps, _ = sift.detectAndCompute(gray, mask)
            sxy = np.float32([k.pt for k in kps])
            fe.BIFUR_DEDUP = cfg["dedup"]
            sk = segment(gray, mask)[1]
            junc = np.float32(fe._junctions(sk)) if sk is not None else np.zeros((0, 2), np.float32)
            if cfg["merge"] and len(junc):
                dist, _ = cKDTree(sxy).query(junc)
                junc = junc[dist >= fe.MERGE_RADIUS]
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
            ax.scatter(sxy[:, 0], sxy[:, 1], s=0.6, c="lime", alpha=0.55, linewidths=0)
            ax.scatter(junc[:, 0], junc[:, 1], s=2.5, c="red", alpha=0.9, linewidths=0)
            ax.set_title(f"{vname} | {pair} | SIFT {len(sxy)} + bifur {len(junc)} = {len(sxy)+len(junc)}", fontsize=10)
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(outdir / f"{pair}.jpg", dpi=95)
            plt.close(fig)
            print(vname, pair, len(sxy) + len(junc), flush=True)


if __name__ == "__main__":
    main_entry()
