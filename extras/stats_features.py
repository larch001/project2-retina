"""模块 ③ 的特征层统计：点数、描述子范数、耗时、去重率、坐标范围。"""
import statistics as st
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(r"E:\LaChi\Documents\大三上\生物医学图像处理\labfinal\具体工作文件夹")
sys.path.insert(0, str(ROOT / "demo"))

import main  # noqa: E402
from feature_extraction import (BIFUR_DEDUP, BIFUR_SIZE, NFEATURES,  # noqa: E402
                                _junctions, _skeleton_of, features)

stats = []
for p in sorted((ROOT / "train" / "images").glob("*.jpg")):
    img = main.read_image(p)
    gray, mask = main.preprocess(img)

    t0 = time.perf_counter()
    xy, desc = features(gray, mask, img.shape)
    dt = time.perf_counter() - t0

    sift = cv.SIFT_create(nfeatures=NFEATURES)
    kp, raw = sift.detectAndCompute(gray, mask)
    skeleton = _skeleton_of(gray, mask)
    junc = _junctions(skeleton) if skeleton is not None else []
    raw_norms = np.linalg.norm(raw, axis=1)

    stats.append(dict(
        file=p.name, total=len(xy), sift=len(kp), bifur=len(junc),
        desc_dim=desc.shape[1], norm_min=float(np.linalg.norm(desc, axis=1).min()),
        norm_max=float(np.linalg.norm(desc, axis=1).max()),
        raw_norm=float(np.median(raw_norms)),
        x_min=float(xy[:, 0].min()), x_max=float(xy[:, 0].max()),
        y_min=float(xy[:, 1].min()), y_max=float(xy[:, 1].max()),
        sec=dt,
    ))

print(f"共 {len(stats)} 张图")
print(f"{'项目':>16s} {'最小':>10s} {'中位':>10s} {'最大':>10s}")
for field, label in [("total", "关键点总数"), ("sift", "SIFT 点"), ("bifur", "分叉点"),
                     ("desc_dim", "描述子维度"), ("raw_norm", "归一化前范数"),
                     ("norm_min", "归一化后范数最小"), ("norm_max", "归一化后范数最大"),
                     ("sec", "耗时(秒)")]:
    vals = [s[field] for s in stats]
    print(f"{label:>16s} {min(vals):>10.2f} {st.median(vals):>10.2f} {max(vals):>10.2f}")

print()
print(f"参数：NFEATURES={NFEATURES}  BIFUR_DEDUP={BIFUR_DEDUP}  BIFUR_SIZE={BIFUR_SIZE}")
first = stats[0]
print(f"坐标范围示例（{first['file']}）：x [{first['x_min']:.0f}, {first['x_max']:.0f}]  "
      f"y [{first['y_min']:.0f}, {first['y_max']:.0f}]  原图 2912×2912")
print(f"平均每张：SIFT {st.mean([s['sift'] for s in stats]):.0f} + 分叉 "
      f"{st.mean([s['bifur'] for s in stats]):.0f} = {st.mean([s['total'] for s in stats]):.0f} 个点，"
      f"耗时 {st.mean([s['sec'] for s in stats]):.2f} 秒")