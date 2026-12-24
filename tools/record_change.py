# ruff: noqa
"""一次修改的完整记录：跑评测 → 对比上一版 → 提示典型变化 → 存档。

用法:
    uv run python tools/record_change.py --by C --note "特征点降到 20-50 个"
    uv run python tools/record_change.py --by C --note "..." --mode vessels

它会：
  1. 跑 compare.py <mode>
  2. 找 history 里最近一次同路线的存档，逐对比较 after_px
  3. 打印进步最大/退步最大的几对（写进报告用）
  4. 调用 tools/save_result.py 存档（生成新的 history CSV + index 行）
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pair = row.get("pair")
            try:
                out[pair] = float(row["after_px"])
            except (TypeError, ValueError):
                pass
    return out


def last_history(mode):
    hist = ROOT / "results" / "history"
    index = hist / "index.csv"
    if not index.exists():
        return None
    rows = list(csv.DictReader(index.open(encoding="utf-8")))
    rows = [r for r in rows if r["mode"] == mode and r["by"] != "lead"]
    if not rows:
        return None
    return hist / rows[-1]["file"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--by", required=True)
    parser.add_argument("--note", required=True)
    parser.add_argument("--mode", default="baseline")
    parser.add_argument("--no-run", action="store_true")
    args = parser.parse_args()

    if not args.no_run:
        subprocess.run([sys.executable, str(ROOT / "compare.py"), args.mode], check=False, cwd=ROOT)

    current = read_csv(ROOT / "results" / f"{args.mode}.csv")
    prev_path = last_history(args.mode)
    if prev_path is not None and prev_path.exists() and current:
        prev = read_csv(prev_path)
        common = sorted(set(current) & set(prev))
        if common:
            deltas = sorted(((prev[k] - current[k], k) for k in common), reverse=True)
            print(f"\n对比上一版（{prev_path.name}）：")
            print("  进步最大：", "  ".join(f"{k} {prev[k]:.2f}->{current[k]:.2f}" for _, k in deltas[:5]))
            print("  退步最大：", "  ".join(f"{k} {prev[k]:.2f}->{current[k]:.2f}" for _, k in deltas[-5:]))
            n_better = sum(1 for d, _ in deltas if d > 0.01)
            n_worse = sum(1 for d, _ in deltas if d < -0.01)
            print(f"  改善 {n_better} 对，退步 {n_worse} 对")

    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "save_result.py"), args.mode, "--by", args.by, "--note", args.note],
        check=False, cwd=ROOT,
    )

    mean = sum(current.values()) / len(current) if current else float("nan")
    print("\n记得在 docs/实验记录.md 里补一行：")
    print(f"| v? | {args.by} | {args.note} | {mean:.4f} | <典型变化对> |")


if __name__ == "__main__":
    main()
