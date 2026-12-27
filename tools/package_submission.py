"""打包正式提交物，并在打包前检查镜像目录与 demo/ 完全同步。

    uv run python tools/package_submission.py --leader 腊炽 --id 3240101909

产出 dist/proj2_<队长>_<学号>.zip，里面是课程要求的 demo/：6 个 .py + README.md + requirements.txt + 三个空目录。
打包源是 提交_Project2/demo（“镜像目录”）；如果它和 demo/ 不一致会先报错，不会打出过期文件。
"""
from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
MIRROR = ROOT / "提交_Project2" / "demo"
FILES = [
    "main.py",
    "preprocessing.py",
    "segmentation.py",
    "feature_extraction.py",
    "matching.py",
    "registration.py",
]
README = "README.md"
REQUIREMENTS = "requirements.txt"
EMPTY_DIRS = ["images", "points", "registred_images"]
BANNED = re.compile(r"^\s*(import|from)\s+(torch|onnxruntime|tensorflow|keras|onnx)\b", re.M)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sync() -> list[str]:
    """镜像目录 提交_Project2/demo 必须和 demo/ 的 7 个文件逐字节一致。"""
    errors = []
    for name in FILES + [README, REQUIREMENTS]:
        src, mirror = DEMO / name, MIRROR / name
        if not src.exists():
            errors.append(f"缺少 demo/{name}")
        elif not mirror.exists():
            errors.append(f"镜像目录缺少 提交_Project2/demo/{name}")
        elif _sha(src) != _sha(mirror):
            errors.append(f"镜像未同步：demo/{name} != 提交_Project2/demo/{name}")
    return errors


def check_files() -> list[str]:
    errors = []
    for name in FILES:
        path = MIRROR / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hit = BANNED.search(text)
        if hit:
            errors.append(f"{name} 里出现了深度学习依赖：{hit.group(0).strip()}（定量测试禁止）")
        if "cv2.imread(" in text or "cv.imread(" in text:
            errors.append(f"{name} 里还有 cv.imread()，中文路径会读不到，改用 read_image()")
    main_py = (MIRROR / "main.py").read_text(encoding="utf-8", errors="replace")
    for token in ("registred_images", "control_points_"):
        if token not in main_py:
            errors.append(f"main.py 里找不到 '{token}'，输出目录/文件名可能不符合要求")
    readme = (MIRROR / README).read_text(encoding="utf-8", errors="replace").lower()
    for dep in ("numpy", "opencv", "scikit-image", "scipy", "simpleitk"):
        if dep not in readme:
            errors.append(f"README.md 没有写出依赖 {dep}（PR #10 后 ⑤ 需要 SimpleITK/SciPy）")
    return errors


def check_outputs() -> list[str]:
    """如果本地有 demo/points 和 demo/registred_images，就顺便校验格式；.gitkeep 不算输出。"""
    errors = []
    points = sorted((DEMO / "points").glob("control_points_*.txt"))
    images = [p for p in sorted((DEMO / "registred_images").glob("*")) if p.name != ".gitkeep"]
    if not points and not images:
        return errors
    for f in points:
        rows = [ln.split() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows:
            errors.append(f"{f.name} 是空的")
            continue
        if any(len(r) != 4 for r in rows):
            errors.append(f"{f.name} 有行不是 4 列")
    if points and images and len(points) != len(images):
        errors.append(f"points 有 {len(points)} 个、registred_images 有 {len(images)} 个，数量对不上")
    return errors


def build(leader: str, student_id: str) -> Path:
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    target = dist / f"proj2_{leader}_{student_id}.zip"
    if target.exists():
        target.unlink()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in FILES + [README, REQUIREMENTS]:
            zf.write(MIRROR / name, f"demo/{name}")
        for d in EMPTY_DIRS:
            zf.writestr(f"demo/{d}/", "")
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--leader", required=True, help="队长姓名")
    parser.add_argument("--id", required=True, help="队长学号")
    parser.add_argument("--force", action="store_true", help="有错误也打包")
    args = parser.parse_args()

    errors = check_sync() + check_files() + check_outputs()
    if errors:
        print("检查发现问题：")
        for e in errors:
            print("  - " + e)
        if not args.force:
            print("\n修完后重跑；确认要硬打就加 --force")
            return 1
    else:
        print("检查通过：镜像=8个文件同步、无深度学习依赖、README/requirements 依赖齐全、输出格式正常。")

    target = build(args.leader, args.id)
    print(f"\n已生成 {target}（{target.stat().st_size / 1024:.1f} KB）")
    print("压缩包内容：")
    with zipfile.ZipFile(target) as zf:
        for info in zf.infolist():
            print(f"  {info.filename}  {info.file_size / 1024:.1f} KB")
    print("\n提交前最后确认：")
    print("  1. 压缩包命名 proj2_队长姓名_学号.zip（已自动生成）")
    print("  2. 只由队长在学在浙大提交")
    print("  3. 在干净目录里解压，放几张测试图跑一遍 python demo/main.py demo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
