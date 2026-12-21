# Demo 运行说明（课程提交物）

本文件夹是 Project 2 的提交物：**程序 + 配准结果**。按助教给的 `project2/demo` 结构组织。

```
demo/
├── main.py              主程序：串起五个模块，产出控制点和配准图
├── preprocessing.py     ① 预处理
├── segmentation.py      ② 血管分割
├── feature_extraction.py ③ 特征点
├── matching.py          ④ 匹配
├── registration.py      ⑤ 配准
├── images/              测试图像放这里（<配对编号>_1.jpg / _2.jpg）
├── points/              输出：control_points_<配对编号>.txt
├── registred_images/    输出：<配对编号>_2.<原扩展名>
└── README.md            本文件
```

---

## 运行环境

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | 3.13 | 仓库用 `uv` 管理，`.venv` 已锁定 |
| opencv-python | ≥ 4.9 | 用到 `SIFT_create`、`USAC_MAGSAC` |
| numpy | ≥ 1.26 | — |
| scikit-image | ≥ 0.22 | 只用 `structural_similarity`（评测用） |

```powershell
# 在仓库根目录
uv sync
```

> 没有 uv 的话：`pip install -r requirements.txt`。

---

## 运行命令

```powershell
# 在仓库根目录执行；demo 是输入/输出根目录
uv run python demo/main.py demo
```

- 输入：`demo/images/` 下所有 `<编号>_1.*` 与配对的 `<编号>_2.*`
- 输出：`demo/points/control_points_<编号>.txt`、`demo/registred_images/<编号>_2.<扩展名>`
- 可选参数：`--max-points 10`（每个配对输出几个控制点，默认 10，与训练集一致；`0` 表示输出全部内点）
- 可选开关：`--vessels`（用血管骨架约束特征点，另一条路线）

**只跑一对**：把那一对图复制进 `demo/images/` 再执行即可。

---

## 输出格式

**`points/control_points_<编号>.txt`**：无表头、空白分隔、4 列，10 行

| 列 | 含义 |
|---|---|
| 1–2 | `<编号>_1` 上的点 `x_fixed y_fixed` |
| 3–4 | `<编号>_2` 上的对应点 `x_moving y_moving` |

坐标为原图像素，x 向右、y 向下，按 `image[y, x]` 索引。

**`registred_images/<编号>_2.<ext>`**：把 `_2` 图配准到 `_1` 坐标系后的结果，尺寸与 `_1` 相同。

---

## 耗时

| 操作 | 单对耗时 | 说明 |
|---|---|---|
| 完整流程（检测 + 匹配 + 配准） | 约 4–5 秒 | 2912×2912 原图，约 7300 个关键点 |
| 20 对照此推算 | 约 80–100 秒 | 实测 `compare.py` 单轮 80 秒 |

内存峰值约 300 MB（匹配时逐块计算相似度矩阵，不会一次性开出 7300² 的矩阵）。

---

## 实测效果（训练集 20 对）

| 指标 | 不配准 | 本程序 |
|---|---|---|
| 控制点平均距离 `after_px` | 56.32 px | **1.89 px** |
| 配准图 SSIM | 0.869 | **0.880** |
| 成功对数 | — | **20 / 20** |

> 说明：这里的"控制点平均距离"是把本程序估出的变换作用到**真值点**上算的（TRE 口径），
> 不是把本程序输出的点逐行与真值点比较。两种口径的差别见 `docs/助教的执行方案.md` 第 5 节。

---

## 与助教脚本的关系

`tools/official/` 里放了助教提供的三个脚本，**只是参考基线**，不参与本程序的运行：

| 脚本 | 作用 |
|---|---|
| `run_submission.py` | 助教的 SIFT/ORB 基线实现（可作对照） |
| `evaluate_train.py` | 助教写的 20 对 TRE + SSIM 评测 |
| `check_landmarks.py` | 分析真值点与血管骨架的距离 |

我们自己的评测入口是仓库根目录的 `compare.py`（结果写入 `results/*.csv`）。