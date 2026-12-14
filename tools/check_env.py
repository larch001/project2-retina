"""一条命令自查环境：新同学拿到仓库先跑这个。

    uv run python tools/check_env.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OK, BAD = "[ OK ]", "[FAIL]"
failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    if not ok:
        failures += 1
    print(f"{OK if ok else BAD} {label}" + (f"  -> {detail}" if detail else ""))


def main() -> None:
    print(f"仓库根目录: {ROOT}\n")

    check(sys.version_info >= (3, 10), "Python >= 3.10", sys.version.split()[0])

    for mod in ("numpy", "cv2", "skimage"):
        try:
            m = __import__(mod)
            check(True, f"import {mod}", getattr(m, "__version__", ""))
        except Exception as exc:  # noqa: BLE001
            check(False, f"import {mod}", f"{exc}（先跑 uv sync）")

    images = sorted((ROOT / "train" / "images").glob("*_1.jpg"))
    points = sorted((ROOT / "train" / "points").glob("control_points_*.txt"))
    check(len(images) == 20, "train/images 有 20 对", f"实际 {len(images)} 对")
    check(len(points) == 20, "train/points 有 20 个标注", f"实际 {len(points)} 个")

    for f in ("demo/main.py", "compare.py", "team.json"):
        check((ROOT / f).exists(), f"{f} 存在")

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    try:
        probe = results / ".probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        check(True, "results/ 可写")
    except OSError as exc:
        check(False, "results/ 可写", str(exc))

    git = shutil.which("git")
    check(git is not None, "git 已安装", git or "去装 Git for Windows")
    if git:
        try:
            branch = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=ROOT, capture_output=True, text=True, timeout=10,
            ).stdout.strip()
            check(bool(branch), "当前在 git 仓库里", branch or "还不是仓库")
        except Exception as exc:  # noqa: BLE001
            check(False, "当前在 git 仓库里", str(exc))

    print()
    if failures:
        print(f"有 {failures} 项没通过，按上面的提示修；修不好把这段输出发群里。")
        raise SystemExit(1)
    print("全部通过。下一步：uv run pytest && uv run python compare.py baseline")


if __name__ == "__main__":
    main()