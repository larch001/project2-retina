"""打包正式提交物，并在打包前把该检查的都检查一遍。

    uv run python tools/package_submission.py --leader 张三 --id 3230101234

产出 dist/proj2_张三_3230101234.zip，里面只有课程要求的 6 个 .py + 运行说明。
"""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
FILES = [
    "main.py",
    "preprocessing.py",
    "segmentation.py",
    "feature_extraction.py",
    "matching.py",
    "registration.py",
]
BANNED = re.compile(r"^\s*(import|from)\s+(torch|onnxruntime|tensorflow|keras|onnx)\b", re.M)

README = """Project 2 运行说明
==================

环境：Python >= 3.10；依赖 numpy、opencv-python、scikit-image。

    python -m pip install -r requirements.txt

运行：把测试图放到 demo/images/（<id>_1.jpg 与 <id>_2.jpg 成对），在项目根目录执行

    python demo/main.py demo

输出：
    demo/points/control_points_<id>.txt         每行 x_fixed y_fixed x_moving y_moving
    demo/registred_images/<id>_2.<原扩展名>      移动图配准到固定图的结果

可选参数：
    --vessels        先用血管分割限制特征点区域
    --max-points N   每个 pair 输出几个控制点（默认 10，和训练集一致；0 = 全部内点）

本实现只使用传统图像处理方法（角点检测、归一化相关匹配、RANSAC 单应变换），
未使用任何深度学习模型或外部数据。
"""


def check_files() -> list[str]:
    errors = []
    for name in FILES:
        path = DEMO / name
        if not path.exists():
            errors.append(f"缺少 {path.relative_to(ROOT)}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hit = BANNED.search(text)
        if hit:
            errors.append(f"{name} 里出现了深度学习依赖：{hit.group(0).strip()}（定量测试禁止）")
        if "cv2.imread(" in text or "cv.imread(" in text:
            errors.append(f"{name} 里还有 cv.imread()，中文路径会读不到，改用 read_image()")
    main_py = (DEMO / "main.py").read_text(encoding="utf-8", errors="replace")
    for token in ("registred_images", "control_points_"):
        if token not in main_py:
            errors.append(f"main.py 里找不到 '{token}'，输出目录/文件名可能不符合要求")
    return errors


def check_outputs() -> list[str]:
    """如果本地有 demo/points 和 demo/registred_images，就顺便校验格式。"""
    errors = []
    points = sorted((DEMO / "points").glob("control_points_*.txt"))
    images = sorted((DEMO / "registred_images").glob("*"))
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
        for name in FILES:
            zf.write(DEMO / name, f"demo/{name}")
        zf.writestr("运行说明.txt", README)
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--leader", required=True, help="队长姓名")
    parser.add_argument("--id", required=True, help="队长学号")
    parser.add_argument("--force", action="store_true", help="有错误也打包")
    args = parser.parse_args()

    errors = check_files() + check_outputs()
    if errors:
        print("检查发现问题：")
        for e in errors:
            print("  - " + e)
        if not args.force:
            print("\n修完后重跑；确认要硬打就加 --force")
            return 1
    else:
        print("检查通过：6 个文件齐全、无深度学习依赖、输出格式正常。")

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