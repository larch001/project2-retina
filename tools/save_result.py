"""把当前成绩存档，形成"进步曲线"。每次有意义的一改，跑完 compare 就存一次。

    uv run python tools/save_result.py baseline --by A
    uv run python tools/save_result.py vessels  --by B --note "blackhat 21->31"
"""
from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "results" / "history"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", help="baseline / vessels / deep")
    parser.add_argument("--by", required=True, help="你的代号 A-E")
    parser.add_argument("--note", default="", help="一句话说明这次改了什么")
    args = parser.parse_args()

    src = ROOT / "results" / f"{args.mode}.csv"
    if not src.exists():
        raise SystemExit(f"找不到 {src}，先跑 compare.py {args.mode}")

    with src.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("pair")]
    ok = [r for r in rows if r.get("after_px") not in (None, "", "FAILED")]
    if not ok:
        raise SystemExit("这一轮全部失败，不存档")

    after = sum(float(r["after_px"]) for r in ok) / len(ok)
    ssim = sum(float(r["ssim_after"]) for r in ok) / len(ok)

    HIST.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M")
    dest = HIST / f"{stamp}_{args.mode}_{args.by}.csv"
    shutil.copyfile(src, dest)

    index = HIST / "index.csv"
    new = not index.exists()
    with index.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["time", "mode", "by", "pairs", "after_px", "ssim_after", "note", "file"])
        writer.writerow([stamp, args.mode, args.by, len(ok), f"{after:.3f}", f"{ssim:.4f}",
                         args.note, dest.name])

    print(f"已存档 {dest.name}: {len(ok)} 对, after_px={after:.2f}, ssim={ssim:.4f}")


if __name__ == "__main__":
    main()