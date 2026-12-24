"""把 results/history 画成进步曲线，答辩 PPT 直接用。

    uv run python tools/weekly.py
    uv run python tools/weekly.py --out reports/progress.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load() -> list[dict]:
    index = ROOT / "results" / "history" / "index.csv"
    if not index.exists():
        return []
    with index.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("after_px")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "reports" / "progress.png"))
    args = parser.parse_args()

    rows = load()
    if not rows:
        raise SystemExit("results/history/index.csv 还没有数据，先跑 tools/save_result.py")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
    modes = sorted({r["mode"] for r in rows})
    for mode in modes:
        series = [r for r in rows if r["mode"] == mode]
        xs = list(range(len(series)))
        ys = [float(r["after_px"]) for r in series]
        ax.plot(xs, ys, marker="o", linewidth=2, label=mode)
        for x, y, r in zip(xs, ys, series, strict=False):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8)
            ax.annotate(r.get("by", ""), (x, y), textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=7, color="gray")

    labels = [f"{r['time'][4:6]}-{r['time'][6:8]}" for r in rows]
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("平均点误差 after_px（越小越好）")
    ax.set_title("Project 2 配准精度进展")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"已保存 {out}")

    print(f"\n{'时间':<14}{'路线':<10}{'谁':<6}{'pair':>5}{'after_px':>10}{'SSIM':>8}  说明")
    for r in rows:
        print(f"{r['time']:<14}{r['mode']:<10}{r.get('by', ''):<6}{r['pairs']:>5}"
              f"{float(r['after_px']):>10.2f}{float(r['ssim_after']):>8.4f}  {r.get('note', '')}")

    best = min(rows, key=lambda r: float(r["after_px"]))
    print(f"\n目前最好：{best['after_px']} px（{best['mode']}，{best.get('by')}，{best['time']}）")


if __name__ == "__main__":
    main()