"""队长的每日例行：同步 → 测试 → 评测 → 刷新看板 → 告警。

    uv run python tools/leader.py              # 全流程（约 3 分钟）
    uv run python tools/leader.py --quick      # 跳过评测，只同步+测试+看板（约 20 秒）
    uv run python tools/leader.py --no-pull    # 不联网

退出码非 0 表示有阻塞项（测试挂了 / 有 pair 跑失败），不要在这种情况下合 PR。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import status as board  # noqa: E402

STALE_DAYS = 2


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, encoding="utf-8",
                          errors="replace", **kw)


def step(n: int, total: int, title: str) -> None:
    print(f"\n[{n}/{total}] {title}")


def tail_line(out: subprocess.CompletedProcess, *keys: str) -> str:
    """取最后一条含关键字的非空行；pytest 的汇总行有时走 stderr，所以两边都看。"""
    text = (out.stdout or "") + "\n" + (out.stderr or "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in reversed(lines):
        if not keys or any(k in line for k in keys):
            return line
    return lines[-1] if lines else ""


def git(*args: str) -> str:
    return board.git(*args)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="跳过 20 对评测")
    parser.add_argument("--no-pull", action="store_true", help="不执行 git pull")
    args = parser.parse_args()

    total = 3 if args.quick else 4
    problems: list[str] = []
    started = time.time()

    if not args.no_pull:
        step(1, total, "同步远程")
        if git("remote"):
            before = git("rev-parse", "HEAD")
            out = run(["git", "pull", "--ff-only"])
            after = git("rev-parse", "HEAD")
            if out.returncode != 0:
                problems.append("git pull 失败：本地有未提交改动或分支分叉，先处理再继续")
                print("  !! " + out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "  !! pull 失败")
            elif before == after:
                print("  已是最新")
            else:
                print(f"  拉取到 {len(git('log', '--oneline', f'{before}..{after}').splitlines())} 个提交")
        else:
            print("  还没有 remote，跳过（队长建好仓库、push 之后这里才会生效）")

    step(2, total, "接口测试")
    # pyproject 里已有 addopts=-q，命令行再加 -q 会变成"双静音"连汇总行都不打，
# 所以这里显式清空 addopts，保证能读到 "N passed"。
    out = run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q"])
    print("  " + tail_line(out, "passed", "failed", "error"))
    if out.returncode != 0:
        problems.append("pytest 未通过 —— 先定位是谁的模块，再合 PR")

    if not args.quick:
        step(3, total, "20 对评测")
        out = run([sys.executable, "compare.py", "baseline"])
        print("  " + tail_line(out, "/ 20", "FAILED", "Expected"))
        if out.returncode != 0:
            problems.append("compare.py 没跑满 20/20 —— 有 pair 崩了，看 results/baseline.csv")

    step(total, total, "刷新状态板")
    out = run([sys.executable, "tools/status.py", "--write"])
    print("  STATUS.md 已更新" if out.returncode == 0 else "  写入失败")

    # ---- 告警：谁停了 / 谁还有 TODO ----
    modules = [board.module_row(m) for m in board.TEAM["modules"]]
    for m in modules:
        age = m["age"]
        days = float(age[:-1]) if age.endswith("d") else float(age[:-1]) / 24
        if days >= STALE_DAYS:
            problems.append(f"{m['name']} 已经 {age} 没动（负责人 {m['owner']}）")
        if m["todos"]:
            print(f"  提醒：{m['name']} 还有 {m['todos']} 个 TODO")

    dirty = git("status", "--short")
    if dirty:
        print(f"  工作区有 {len(dirty.splitlines())} 个未提交改动")

    elapsed = time.time() - started
    print(f"\n完成，用时 {elapsed:.0f}s")
    if problems:
        print("\n需要处理：")
        for p in problems:
            print("  - " + p)
        return 1
    print("一切正常，可以合 PR。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())