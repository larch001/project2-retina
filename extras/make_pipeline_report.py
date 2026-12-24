# ruff: noqa
"""为全部 20 对图生成每一步的结果图（预处理 / 分割 / 特征点 / 匹配 / 配准）。

输出：
  reports/pipeline/<pair>/01_preprocess.png
  reports/pipeline/<pair>/02_segmentation.png
  reports/pipeline/<pair>/03_features.png
  reports/pipeline/<pair>/04_matching.png
  reports/pipeline/<pair>/05_registration.png
  reports/pipeline/index.html
"""
import html
import sys
import time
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

OUT = ROOT / "reports" / "pipeline"
PAIRS = sorted((ROOT / "train" / "images").glob("*_1.jpg"))
SCALE = 2912.0 / 1200.0


def load(pair_path):
    key = pair_path.stem[:-2]
    a = main.read_image(pair_path)
    b = main.read_image(pair_path.with_name(key + "_2.jpg"))
    g = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")
    return key, a, b, g


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def step_preprocess(key, a):
    gray, mask = main.preprocess(a)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    axes[0].imshow(cv.cvtColor(a, cv.COLOR_BGR2RGB)); axes[0].set_title("original (BGR->RGB)")
    axes[1].imshow(a[:, :, 1], cmap="gray", vmin=0, vmax=255); axes[1].set_title("green channel")
    axes[2].imshow(gray, cmap="gray", vmin=0, vmax=255); axes[2].set_title("equalizeHist (1200x1200)")
    axes[3].imshow(mask, cmap="gray", vmin=0, vmax=255); axes[3].set_title("FOV mask")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{key}  step 1: preprocess", fontsize=12)
    save(fig, OUT / key / "01_preprocess.png")


def step_segmentation(key, gray, mask):
    vessels, skeleton = segment(gray, mask)
    overlay = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
    overlay[vessels > 0] = (0.6 * overlay[vessels > 0] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    overlay[skeleton > 0] = (255, 255, 0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    axes[0].imshow(gray, cmap="gray"); axes[0].set_title("gray")
    axes[1].imshow(vessels, cmap="gray"); axes[1].set_title("vessels (method C)")
    axes[2].imshow(overlay); axes[2].set_title("overlay: red=vessels yellow=skeleton")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{key}  step 2: segmentation (vessel cover {(vessels>0).mean()*100:.1f}%)", fontsize=12)
    save(fig, OUT / key / "02_segmentation.png")


def step_features(key, gray, mask, xa, da):
    n_sift = 4000
    # 分离：从原图取 SIFT 点和分叉点的方式与模块一致，这里直接用模块的输出画图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].imshow(gray, cmap="gray")
    pts = xa / SCALE
    axes[0].scatter(pts[:, 0], pts[:, 1], s=1.5, c="lime", alpha=0.7)
    axes[0].set_title(f"all keypoints ({len(xa)})")
    axes[1].imshow(gray, cmap="gray")
    axes[1].scatter(pts[:, 0], pts[:, 1], s=2, c="cyan", alpha=0.8)
    axes[1].set_xlim(300, 700); axes[1].set_ylim(700, 300)
    axes[1].set_title("zoom: 400x400")
    axes[2].axis("off")
    fig.suptitle(f"{key}  step 3: features (SIFT + vessel bifurcations)", fontsize=12)
    for ax in axes[:2]:
        ax.axis("off")
    save(fig, OUT / key / "03_features.png")


def step_matching(key, a, b, xm, ym, inliers):
    w = 640
    ha = int(a.shape[0] * w / a.shape[1])
    ia = cv.resize(a, (w, ha)); ib = cv.resize(b, (w, ha))
    canvas = np.hstack([ia, ib])
    ah, aw = a.shape[:2]
    inlier_set = {(round(float(r[0]), 1), round(float(r[1]), 1)) for r in inliers}
    for (x1, y1), (x2, y2) in zip(xm, ym):
        p1 = (int(x1 / aw * w), int(y1 / ah * ha))
        p2 = (int(x2 / aw * w) + w, int(y2 / ah * ha))
        col = (0, 255, 0) if (round(float(x1), 1), round(float(y1), 1)) in inlier_set else (255, 0, 0)
        cv.line(canvas, p1, p2, col, 1)
    fig, ax = plt.subplots(1, 1, figsize=(13, 5.2))
    ax.imshow(cv.cvtColor(canvas, cv.COLOR_BGR2RGB))
    ax.set_title(f"{key}  step 4: matching  ({len(xm)} matches, {len(inliers)} inliers; green=inlier, red=rejected)")
    ax.axis("off")
    save(fig, OUT / key / "04_matching.png")


def step_registration(key, a, b, warped, g, H):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv.cvtColor(a, cv.COLOR_BGR2RGB)); axes[0].set_title("fixed image a")
    axes[1].imshow(cv.cvtColor(b, cv.COLOR_BGR2RGB)); axes[1].set_title("moving image b")
    axes[2].imshow(cv.cvtColor(warped, cv.COLOR_BGR2RGB)); axes[2].set_title("registered b -> a")
    for ax in axes:
        ax.axis("off")
    mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), H)[:, 0]
    err = float(np.linalg.norm(mapped - g[:, :2], axis=1).mean())
    fig.suptitle(f"{key}  step 5: registration  (after_px = {err:.3f} px)", fontsize=12)
    save(fig, OUT / key / "05_registration.png")
    return err


def main_entry():
    OUT.mkdir(parents=True, exist_ok=True)
    cards = []
    t0 = time.perf_counter()
    for p in PAIRS:
        key, a, b, g = load(p)
        (OUT / key).mkdir(parents=True, exist_ok=True)
        gray, mask = main.preprocess(a)
        step_preprocess(key, a)
        step_segmentation(key, gray, mask)
        xa, da = main.extract(a, False)
        xb, db = main.extract(b, False)
        step_features(key, gray, mask, xa, da)
        xm, ym = main.match(xa, da, xb, db)
        warped, inl, H = main.register(a, b, xm, ym)
        step_matching(key, a, b, xm, ym, inl)
        err = step_registration(key, a, b, warped, g, H)
        cards.append((key, err, len(xm), len(inl)))
        print(f"[{key}] after={err:.3f}  matches={len(xm)}  inliers={len(inl)}  "
              f"({time.perf_counter()-t0:.0f}s)", flush=True)

    rows = "\n".join(
        f'<tr><td>{k}</td><td>{e:.3f}</td><td>{m}</td><td>{i}</td>'
        f'<td><a href="{k}/01_preprocess.png">pre</a> '
        f'<a href="{k}/02_segmentation.png">seg</a> '
        f'<a href="{k}/03_features.png">feat</a> '
        f'<a href="{k}/04_matching.png">match</a> '
        f'<a href="{k}/05_registration.png">reg</a></td></tr>'
        for k, e, m, i in sorted(cards, key=lambda c: -c[1]))
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>pipeline steps</title>
<style>body{{font-family:sans-serif;margin:24px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:4px 8px;text-align:center}}img{{width:100%;max-width:1100px}}</style></head><body>
<h1>每一步的处理结果（20 对）</h1>
<p>按 after_px 从差到好排序。点击链接看各步骤大图；下方为每对的汇总缩略图。</p>
<table><tr><th>pair</th><th>after_px</th><th>matches</th><th>inliers</th><th>steps</th></tr>{rows}</table>
{''.join(f'<h2>{k}</h2><img src="{k}/01_preprocess.png"><img src="{k}/02_segmentation.png"><img src="{k}/03_features.png"><img src="{k}/04_matching.png"><img src="{k}/05_registration.png">' for k, _, _, _ in sorted(cards))}
</body></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("写入", OUT / "index.html")


if __name__ == "__main__":
    main_entry()
