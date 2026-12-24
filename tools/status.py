"""全组进度看板：模块负责人 / 最近改动 / TODO 数 / 最新指标。

    uv run python tools/status.py            # 只看
    uv run python tools/status.py --write    # 同时刷新 STATUS.md 的 AUTO 区块
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

# Windows 控制台默认 GBK，中文会乱码：切成 UTF-8（仅在真终端下生效）
if sys.platform == "win32":
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

ROOT = Path(__file__).resolve().parents[1]
TEAM = json.loads((ROOT / "team.json").read_text(encoding="utf-8"))
MARK_BEGIN = "<!-- AUTO:STATUS -->"
MARK_END = "<!-- /AUTO:STATUS -->"


def git(*args: str) -> str:
    """调用 git；便携版/没进 PATH 时按常见位置兜底。"""
    candidates = ["git"]
    for extra in (
        Path.home() / "AppData/Local/PortableGit/bin/git.exe",
        Path("C:/Program Files/Git/cmd/git.exe"),
    ):
        if extra.exists():
            candidates.append(str(extra))
    for exe in candidates:
        try:
            out = subprocess.run(
                [exe, *args],
                cwd=ROOT,
                capture_output=True,
                encoding="utf-8",
                errors="replace",   # git 输出是 UTF-8，Windows 默认按 GBK 解码会炸
                timeout=10,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            continue
        if out.returncode == 0 and out.stdout:
            return out.stdout.strip()
    return ""


def module_row(mod: dict) -> dict:
    path = ROOT / mod["file"]
    if not path.exists():
        return {**mod, "lines": 0, "age": "-", "todos": 0, "commit": "缺失"}
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.count("\n") + 1
    todos = sum(text.count(tag) for tag in ("TODO", "FIXME", "XXX"))
    age_h = (time.time() - path.stat().st_mtime) / 3600
    age = f"{age_h:.0f}h" if age_h < 48 else f"{age_h / 24:.0f}d"
    commit = git("log", "-1", "--format=%h %s", "--", mod["file"]) or "未提交"
    if len(commit) > 42:
        commit = commit[:39] + "..."
    return {**mod, "lines": lines, "age": age, "todos": todos, "commit": commit}


def read_results() -> list[dict]:
    rows = []
    for path in sorted((ROOT / "results").glob("*.csv")):
        if path.name == "index.csv":
            continue
        with path.open(encoding="utf-8", newline="") as f:
            data = [r for r in csv.DictReader(f) if r.get("pair")]
        ok = [r for r in data if r.get("after_px") not in (None, "", "FAILED")]
        if not ok:
            continue
        rows.append(
            {
                "mode": path.stem,
                "pairs": f"{len(ok)}/{len(data)}",
                "after": sum(float(r["after_px"]) for r in ok) / len(ok),
                "before": sum(float(r["before_px"]) for r in ok) / len(ok),
                "ssim": sum(float(r["ssim_after"]) for r in ok) / len(ok),
                "file": path.name,
            }
        )
    return rows


def render(modules: list[dict], results: list[dict]) -> str:
    lines = ["### 模块", "", "| 模块 | 负责人 | 文件 | 行数 | 改动 | TODO | 最近提交 |", "|---|---|---|---|---|---|---|"]
    for m in modules:
        lines.append(
            f"| {m['name']} | {TEAM['members'].get(m['owner'], m['owner'])} | "
            f"`{m['file']}` | {m['lines']} | {m['age']} | {m['todos']} | {m['commit']} |"
        )
    lines += ["", "### 最新自测", ""]
    if results:
        lines += ["| 路线 | 成功/总数 | 配准前(px) | 配准后(px) | SSIM | 文件 |", "|---|---|---|---|---|---|"]
        for r in results:
            lines.append(
                f"| {r['mode']} | {r['pairs']} | {r['before']:.2f} | **{r['after']:.2f}** | "
                f"{r['ssim']:.4f} | `results/{r['file']}` |"
            )
    else:
        lines.append("（还没有结果，先跑 `uv run python compare.py baseline`）")
    lines += ["", f"_更新时间：{time.strftime('%Y-%m-%d %H:%M')}_"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="把结果写回 STATUS.md")
    args = parser.parse_args()

    modules = [module_row(m) for m in TEAM["modules"]]
    results = read_results()
    text = render(modules, results)
    print(text)

    if args.write:
        status = ROOT / "STATUS.md"
        body = status.read_text(encoding="utf-8")
        if MARK_BEGIN in body and MARK_END in body:
            head, rest = body.split(MARK_BEGIN, 1)
            _, tail = rest.split(MARK_END, 1)
            body = f"{head}{MARK_BEGIN}\n{text}\n{MARK_END}{tail}"
        else:
            body = body + "\n" + MARK_BEGIN + "\n" + text + "\n" + MARK_END + "\n"
        status.write_text(body, encoding="utf-8")
        print(f"\n已写入 {status.name}")


if __name__ == "__main__":
    main()