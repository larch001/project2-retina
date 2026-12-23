# ruff: noqa
"""三种尝试的逐代实验（在 main 上，只改 ③ 的参数/描述子）。

用法: uv run python extras/attempts/run_attempts.py A|B|C
每一代：跑 20 对 → 存 CSV → 汇总均值 → 画曲线/逐对图。
"""
import csv
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))
sys.path.insert(0, str(ROOT / "extras"))

import main  # noqa: E402
import feature_extraction as fe  # noqa: E402

OUT = ROOT / "reports" / "attempts"
PAIRS = sorted((ROOT / "train" / "images").glob("*_1.jpg"))


def load_pairs():
    out = []
    for p in PAIRS:
        key = p.stem[:-2]
        a = main.read_image(p)
        b = main.read_image(p.with_name(key + "_2.jpg"))
        g = np.loadtxt(ROOT / "train" / "points" / f"control_points_{key}.txt")
        out.append((key, a, b, g))
    return out


def eval_config(pairs):
    rows = []
    t0 = time.perf_counter()
    for key, a, b, g in pairs:
        try:
            out, pts, H = main.process(a, b)
            mapped = cv.perspectiveTransform(g[:, None, 2:].copy(), H)[:, 0]
            err = float(np.linalg.norm(mapped - g[:, :2], axis=1).mean())
            rows.append((key, len(pts), round(err, 6)))
        except Exception as exc:
            print("   ", key, repr(exc), flush=True)
            rows.append((key, 0, float("nan")))
    mean = float(np.nanmean([r[2] for r in rows]))
    print(f"    {mean:.4f}  ({time.perf_counter()-t0:.0f}s)", flush=True)
    return rows, mean


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair", "inliers", "after_px"])
        w.writerows(rows)


def plot_attempt(name, gens, mean_history):
    """gens: list of (label, rows); mean_history: list of mean."""
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    # curve
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = range(len(gens))
    ax.plot(list(xs), mean_history, marker="o")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([g[0] for g in gens], rotation=20, ha="right")
    ax.set_ylabel("after_px (mean of 20 pairs)")
    ax.set_title(name + ": after_px by generation")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curve.png", dpi=110)
    plt.close(fig)
    # per-pair bars: baseline vs each gen (delta)
    base = {r[0]: r[2] for r in gens[0][1]}
    fig, ax = plt.subplots(figsize=(12, 4.5))
    keys = [g for g in base]
    width = 0.8 / len(gens)
    for i, (label, rows) in enumerate(gens):
        d = {r[0]: r[2] for r in rows}
        ax.bar([k for k in keys], [d[k] - base[k] for k in keys], width=width if len(gens) > 1 else 0.7,
               label=label, bottom=0)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=45, fontsize=7)
    ax.set_ylabel("after_px delta vs gen0")
    ax.set_title(name + ": per-pair change (negative = better)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "per_pair.png", dpi=110)
    plt.close(fig)


def do_attempt(name, gens, pairs):
    """gens: list of (label, setup_callable)."""
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    results = []
    means = []
    for label, setup in gens:
        print(f"[{name}] {label}", flush=True)
        setup()
        rows, mean = eval_config(pairs)
        save_csv(out / (label.replace(" ", "_") + ".csv"), rows)
        results.append((label, rows))
        means.append(mean)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["generation", "after_px_mean"])
        for (label, _), m in zip(gens, means):
            w.writerow([label, round(m, 4)])
    plot_attempt(name, results, means)
    print(f"[{name}] done: " + "  ".join(f"{l}={m:.4f}" for (l, _), m in zip(gens, means)), flush=True)
    return results, means


def rootsift_wrap():
    orig = fe.features_with_skeleton

    def wrapped(gray, mask, original_shape):
        xy, desc = orig(gray, mask, original_shape, fe._skeleton_of(gray, mask))
        d = desc / (desc.sum(axis=1, keepdims=True) + 1e-8)
        d = np.sqrt(d)
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
        return xy, d.astype(np.float32)

    main.features = wrapped


def main_entry():
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    pairs = load_pairs()

    if which == "A":
        def set_n(n):
            def setup():
                fe.NFEATURES = n
                main.features = fe.features
            return setup
        gens = [("gen0_4000", set_n(4000)), ("gen1_5000", set_n(5000)),
                ("gen2_6000", set_n(6000)), ("gen3_8000", set_n(8000))]
        do_attempt("A_nfeatures", gens, pairs)
    elif which == "B":
        fe.NFEATURES = 6000          # 在 A 的最好配置（6000 点）上做
        fe.BIFUR_SIZE = 6.0
        fe.BIFUR_DEDUP = 10

        def set_feats(cls):
            def setup():
                if cls == "sift":
                    main.features = fe.features
                else:
                    rootsift_wrap()
            return setup
        gens = [("gen0_sift6000", set_feats("sift")), ("gen1_rootsift6000", set_feats("rootsift"))]
        do_attempt("B_descriptor", gens, pairs)
    elif which == "C":
        fe.NFEATURES = 6000          # 在 A 的最好配置（6000 点）上做
        def set_bifur(size, dedup):
            def setup():
                fe.BIFUR_SIZE = size
                fe.BIFUR_DEDUP = dedup
                main.features = fe.features
            return setup
        gens = [("gen0_6000_base", set_bifur(6.0, 10)),
                ("gen1_size10", set_bifur(10.0, 10)),
                ("gen2_dedup6", set_bifur(6.0, 6)),
                ("gen3_dedup14", set_bifur(6.0, 14))]
        do_attempt("C_bifurcation", gens, pairs)


if __name__ == "__main__":
    main_entry()
