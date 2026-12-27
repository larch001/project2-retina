# Project 2 提交物（demo/）

本文件夹是课程提交的代码：6 个 `.py`（`main.py` + 五个模块）、`requirements.txt` 和本 README。
`images/`（输入）、`points/`（输出控制点）、`registred_images/`（输出配准图）按助教说明保留为空目录。

## 环境

- Python >= 3.10（开发用 3.13）
- 依赖见 `requirements.txt`：numpy >= 1.26、opencv-python >= 4.9（SIFT、USAC_MAGSAC）、scikit-image >= 0.22（骨架细化、SSIM）、scipy >= 1.11、simpleitk >= 2.4（⑤ 局部 Demons 校正）

```powershell
# 在 demo/ 目录下：
pip install -r requirements.txt
# 或直接：
pip install "numpy>=1.26" "opencv-python>=4.9" "scikit-image>=0.22" "scipy>=1.11" "simpleitk>=2.4"
# 在本仓库里也可以： uv sync
```

## 运行

```powershell
# 在 demo/ 的上一级目录执行（demo 是输入/输出根目录）
python demo/main.py demo
# 或进入 demo/ 后： python main.py .
```

- 输入：`demo/images/` 下所有 `<编号>_1.<ext>` 与配对的 `<编号>_2.<ext>`（按文件名 `_1`/`_2` 配对）
- 输出：`demo/points/control_points_<编号>.txt`、`demo/registred_images/<编号>_2.<ext>`
- 可选参数：`--max-points N`（不填 = 自动 20–50 个控制点；`0` = 全部内点）、`--vessels`（血管约束特征路线）
- 只跑一对：把那一对图复制进 `demo/images/` 再执行

## 输出格式

`points/control_points_<编号>.txt`：无表头、空白分隔、4 列
（`x_fixed y_fixed x_moving y_moving`，原图坐标，x 向右 y 向下）；每对 20–50 行。
`registred_images/<编号>_2.<ext>`：把 `_2` 配准到 `_1` 的图，尺寸与 `_1` 相同。

## 当前实现（2026-12-27）

- ① `preprocessing.py`：绿通道 → 1200×1200 → 视场掩膜 → 光照校正
  `preprocess_illumination_corrected(blend=0.55)`（掩膜内高斯 σ60 背景校正 + CLAHE 2.0/8×8，与直方图均衡 55/45 融合）
- ② `segmentation.py`：默认 C，同时提供 B20；③ 显式调用 `segment(gray, mask, "B20")`
- ③ `feature_extraction.py`：从 B20 骨架只取交叉点（X 型 4 臂 / Y 型 3 臂，以及多半径补回的粗大血管交叉），**不输出端点**；
  按 quality（粗细 + 多半径稳定性 + 对比度）排序，做自适应去重（合并半径 = max(4px, 1.5×该处血管粗细)）；
  再把 18px 内连成一串的候选（≥4 个）合并成一个（取 quality 最高）——去掉“主干上一串十几个点”；
  128 维 SIFT 描述子（L2 归一化）；每图 125–265 个（平均 189.7）
- ④ `matching.py`：双向互检 + 0.65 + 全局/局部仿射几何筛选；PR #9 起，传入原图时（`match(..., images=(a,b))`）在 2912 原图上做精修、双向复核与补点；旧的 4 参数调用保持粗匹配
- ⑤ `registration.py`：USAC_MAGSAC 估计全局单应 `H` 并 warp；再用绿色通道细节 + **微分同胚 Demons** 校正局部位移（PR #10）。`register()` 保持三项返回；新增 `register_with_field()` / `forward_points()` 供完整位移场 / 点映射
- `main.py`：调用 `match(..., images=(a,b))`；`select_points` 从内点里选 20–50 个控制点

## 实测（训练集 20 对，内部自测，非最终成绩）

- `compare.py baseline`：**20 / 20 成功**，`after_px`（仅按全局 `H`）**2.0905 px**，SSIM **0.88647**，平均内点 **259.8**；不配准 56.32 px / 0.82674
- 完整点映射（`register_with_field` + `forward_points`，含局部位移场）：平均点误差 **1.5510 px**（全局 H 为 2.0905；15 对改善、5 对上升），SSIM 0.88647
