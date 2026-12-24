# Project 2 提交物（demo/）

本文件夹是课程提交的代码。6 个 `.py`：`main.py` + 五个模块。
`images/`（输入）、`points/`（输出控制点）、`registred_images/`（输出配准图）按助教说明保留为空目录，
测试时把图片放进去即可。

## 环境

- Python 3.13
- numpy >= 1.26
- opencv-python >= 4.9（SIFT、USAC_MAGSAC）
- scikit-image >= 0.22（分割里的 zhang 细化；评测的 SSIM）

```powershell
# 在仓库根目录（pyproject.toml 所在处）
uv sync
```

## 运行

```powershell
# 在仓库根目录执行；demo 是输入/输出根目录
uv run python demo/main.py demo
```

- 输入：`demo/images/` 下所有 `<编号>_1.<ext>` 与配对的 `<编号>_2.<ext>`（按 `_1` / `_2` 文件名配对，不依赖扩展名）
- 输出：`demo/points/control_points_<编号>.txt`、`demo/registred_images/<编号>_2.<ext>`
- 可选：`--max-points N`（不填 = 自动 20–50 个控制点；`0` = 全部内点）、`--vessels`（血管约束特征路线）
- 只跑一对：把那一对图复制进 `demo/images/` 再执行

## 输出格式

`points/control_points_<编号>.txt`：无表头、空白分隔、4 列
（`x_fixed y_fixed x_moving y_moving`，原图坐标，x 向右 y 向下）；每对 20–50 行。
`registred_images/<编号>_2.<ext>`：把 `_2` 配准到 `_1` 的图，尺寸与 `_1` 相同。

## 当前实现（2026-12-24）

- ① `preprocessing.py`：绿通道 → 1200×1200 → 视场掩膜 → 光照校正
  `preprocess_illumination_corrected(blend=0.55)`（掩膜内高斯 σ60 背景校正 + CLAHE 2.0/8×8，与直方图均衡 55/45 融合）
- ② `segmentation.py`：默认 C，另外提供 B20；本提交里 ③ 显式调用 `segment(gray, mask, "B20")`
- ③ `feature_extraction.py`：只从 B20 的骨架取点，15–35 个：交叉点（X/Y 型）、加最多 5 个较粗的骨架端点；
  quality = 粗细 + 多半径稳定性 + 对比度；带质量权重的最远点采样；SIFT 128 维描述子（L2 归一化）
- ④ `matching.py`：互检 + 全局/局部仿射几何筛选
- ⑤ `registration.py`：USAC_MAGSAC 估单应变换

## 已知状态

开发中：最近一次 20 对训练集自测 **17/20 成功**（3 对 `Too few matches`），after_px 平均 **550.18 px**，
还达不到可用水平。当前 ③ 的点都在 B20 骨架上，但跨两张图的重复率低，导致匹配失败。
历史最好版本是旧预处理 + C 骨架 + v8 特征（SIFT 6000 + 分叉点）：20/20、after_px 1.8403 px；
那套代码保留在 git 历史中，不在本 demo 当前代码里。
