# ruff: noqa
"""生成 A/B 本轮更新的对比图。"""
import sys
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))

import main  # noqa: E402
import segmentation  # noqa: E402
from preprocessing import preprocess  # noqa: E402
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('prep_a', str(Path(__file__).with_name('prep_a.py')))
prep_a = _ilu.module_from_spec(_spec); _spec.loader.exec_module(prep_a)
preprocess_illumination_corrected = prep_a.preprocess_illumination_corrected

OUT = ROOT / "reports"
PAIRS = sorted((ROOT / "train" / "images").glob("*_1.jpg"))


def fig_a():
    img = main.read_image(PAIRS[0])
    green = cv.resize(img[:, :, 1], (1200, 1200), interpolation=cv.INTER_AREA)
    eq = cv.equalizeHist(green)
    corr, mask = preprocess_illumination_corrected(img, blend=1.0)
    blend, _ = preprocess_illumination_corrected(img, blend=0.55)
    panels = [(green, "green channel (raw)"), (eq, "equalizeHist (baseline)"),
              (corr, "illumination-corrected + CLAHE (blend=1)"),
              (blend, "A's default: 45% equalize + 55% corrected")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    p = OUT / "AB-preprocess-comparison.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    print("写入", p.name)


def fig_b():
    img = main.read_image(PAIRS[0])
    gray, mask = preprocess(img)

    segmentation.ACTIVE_METHOD = "C"
    v_c, s_c = segmentation.segment(gray, mask)
    segmentation.ACTIVE_METHOD = "B20"
    v_b, s_b = segmentation.segment(gray, mask)

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes[0, 0].imshow(gray, cmap="gray"); axes[0, 0].set_title("preprocessed gray")
    axes[0, 1].imshow(v_c, cmap="gray"); axes[0, 1].set_title("method C: vessels")
    axes[1, 0].imshow(v_b, cmap="gray"); axes[1, 0].set_title("method B20: vessels")
    overlay = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
    overlay[s_b > 0] = (255, 60, 60)
    axes[1, 1].imshow(overlay); axes[1, 1].set_title("B20 skeleton in red")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    p = OUT / "AB-segmentation-comparison.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    print("写入", p.name)
    print(f"C: vessels {(v_c>0).mean()*100:.1f}% skeleton {(s_c>0).sum()} | "
          f"B20: vessels {(v_b>0).mean()*100:.1f}% skeleton {(s_b>0).sum()}")


if __name__ == "__main__":
    fig_a()
    fig_b()


