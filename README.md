# Project 2｜眼底图像特征提取与配准

> **当前状态（2026-12-27，PR #9 + PR #10 合并后）**
> - **提交只用 提交_Project2/**（里面 demo/ 是当前 demo/ 的干净副本：6 个 .py + README.md + requirements.txt + 空目录）。
> - ③ 最新的图在 reports/第二步/；reports/ 的其余子目录、docs/、extras/ 等是过程记录（展示用，保留）。
> - 当前主线：20/20 成功；`compare.py` 的 `after_px`（仅全局 H）**2.0905 px**、SSIM **0.88647**、平均内点 **259.8**；按完整位移场（`register_with_field` + `forward_points`）平均点误差 **1.5510 px**（15 对改善 / 5 对上升）。均为训练集 20 对内部自测，非最终成绩。
> - 流程：① PR #5 光照校正 → ② B20 → ③ 全交叉点（去重、无端点、18px 密集串合并，每图平均 189.7）→ ④ C 版原图精修/补点 → ⑤ MAGSAC++ 全局单应 + 微分同胚 Demons 局部校正。
> - 本文件下面写的是较早的说明（1.8938 等历史值）；当前以 results/baseline.csv、results/history/20261227_1527_baseline_E.csv、results/history/20261227_pr10_field_eval.csv 与 docs/实验记录.md 为准。

同一只眼睛先后拍两张眼底照片，找出两张图之间的对应点，估计变换矩阵，把第二张对齐到第一张上。

**提交物只有 6 个 `.py`**：`demo/main.py` + 五个模块。其余都是协作和评测工具。

| 指标 | 最初版本 | 现在 |
|---|---|---|
| 控制点平均距离 `after_px`（越小越好） | 5.0068 | **1.8938** |
| 图像相似度 `ssim_after`（越接近 1 越好） | 0.8695 | **0.8797** |
| 20 对成功率 | 20 / 20 | 20 / 20 |

---

## 5 分钟跑通

```powershell
git clone https://github.com/larch001/project2-retina.git
cd project2-retina
# 把课程给的 train/ 数据放进根目录（train/images 不进 git，train/points 已在库里）
uv sync
uv run pytest -o addopts= -q            # 期望：19 passed
uv run python compare.py baseline       # 期望：20 / 20，after_px 1.8938（约 80 秒）
```

两条都对，说明环境一致。任何一条不对，先看 [环境与运维](docs/环境与运维.md)，别往下改代码。

> 国内网络需要先配代理，否则 `git clone` / `git push` 会卡住：
> `git config --global http.https://github.com.proxy http://127.0.0.1:7897`

---

## 谁负责什么

| 模块 | 文件 | 函数 | 负责人 |
|---|---|---|---|
| ① 预处理 | `demo/preprocessing.py` | `preprocess(image) -> gray, mask` | 杨逸轩 |
| ② 血管分割 | `demo/segmentation.py` | `segment(gray, mask) -> vessels, skeleton` | 郭麟阁 |
| ③ 特征点 | `demo/feature_extraction.py` | `features(gray, mask, original_shape) -> xy, desc` | 腊炽 |
| ④ 匹配 | `demo/matching.py` | `match(x, d, y, e) -> x_match, y_match` | 汤亦成 |
| ⑤ 配准 | `demo/registration.py` | `register(a, b, x, y) -> warped, inliers, H` | 朱晨露 |

**只改自己那一行对应的文件。** `demo/main.py`、`compare.py`、`tests/` 由队长维护。

接口不能改：函数名、参数顺序、返回个数。`tests/test_contracts.py` 里那 5 个测试就是接口说明书。

---

## 每天怎么干活

```powershell
git switch main && git pull          # ① 先同步
uv sync                              # ② 别人可能加了依赖
git switch -c feat/<字母>-<模块>      # ③ 切自己的分支

# ④ 改自己的文件，然后自己验证
uv run pytest -o addopts= -q         #    接口没坏（必须 19 passed）
uv run ruff check demo tests tools   #    风格
uv run python compare.py baseline    #    指标没退步

# ⑤ 提交并推送
git add demo/xxx.py
git commit -m "feat(features): 说明改了什么"
git push -u origin feat/<字母>-<模块>
```

推完去 GitHub 点 **Compare & pull request** → 创建 → 等 CI 变绿 → 队长合并。

**PR 只是"请求合并"，队长点了 Merge 之后代码才真的进 `main`。**

---

## 三条规则

1. **只改自己的文件。** 要改别人的，先在群里说。
2. **push 之前 `pytest` 必须绿。** 红了就是接口被弄坏了。
3. **提交物里不许读 `train/points/`。** 那是评分用的标准答案，读了算作弊；画图、对比人工点一律放 `extras/`。

---

## 常用命令

| 想干什么 | 命令 |
|---|---|
| 接口测试 | `uv run pytest -o addopts= -q` |
| 主线评测（跳过血管分割） | `uv run python compare.py baseline` |
| 血管分割路线 | `uv run python compare.py vessels` |
| 环境自查 | `uv run python tools/check_env.py` |
| 存档一次成绩 | `uv run python tools/save_result.py baseline --by C --note "改了什么"` |
| 看全组进度 / 刷新看板 | `uv run python tools/status.py`（加 `--write` 写回） |
| 出进步曲线 | `uv run python tools/weekly.py` |
| 打包提交物 | `uv run python tools/package_submission.py --leader 姓名 --id 学号` |
| 输出提交用的控制点与配准图 | `uv run python demo/main.py demo` |
| 画关键点 / 配准对比图 | `uv run python extras/plot_keypoints.py`、`extras/plot_registration.py S08` |
| 复现特征点消融表 | `uv run python extras/ablation_features.py --quick` |

> 不要手动激活虚拟环境，不要 `pip install`。加依赖用 `uv add 包名`，把 `pyproject.toml` 和 `uv.lock` 一起提交。

---

## 指标怎么读

`results/*.csv` 每行一对图：

| 列 | 含义 |
|---|---|
| `inliers` | 几何检验通过的内点数 |
| `before_px` | 不配准时 10 个人工点的平均距离（56.32） |
| `after_px` | **配准后**的平均距离，主指标，越小越好 |
| `ssim_before` / `ssim_after` | 绿通道缩到 512² 后的 SSIM |

`results/reference.csv` 保留最初版本的成绩（5.01），用来对比进步幅度。

**关于极限**：用真值点自拟合单应的下限是 1.4956，我们是 1.8938。
约 79% 的误差来自标注噪声和单应模型的局限，不是算法不够好。

---

## 目录

```
demo/            提交物：main.py + 五个模块 + images/ points/ registred_images/ + README.md
train/           课程数据：images（不入库）+ points（真值，入库）
compare.py       我们的评测入口（20 对 TRE + SSIM）→ results/
tests/           接口契约测试（CI 也跑）
tools/           进度板 / 成绩存档 / 环境自查 / 打包；tools/official/ 是附加参考脚本（不在原始压缩包内）
extras/          实验与可视化脚本（不属于提交物）
results/         baseline.csv, vessels.csv, reference.csv, history/
reports/         各人的实验数据与插图
docs/            文档（见下方文档地图）
STATUS.md        进度板
team.json        谁负责哪个模块
pyproject.toml   依赖与工具配置（uv）
```

---

## 和助教给的 `project2/` 目录对照

原始压缩包（完全无改动版）里只有这四样：

```
project2/
├── README.md          （数据与提交说明）
├── demo_S08.png       （训练点位叠图示例）
├── demo/              （README.md、your_code.ipynb、images/ points/ registred_images/）
└── train/             （images/ 40 张、points/ 20 个真值文件）
```

| 助教原始结构 | 本仓库对应物 |
|---|---|
| `demo/`（提交这个文件夹） | `demo/`：6 个 `.py` + `README.md` + 三个空目录（结构与原始包一致） |
| `train/images`、`train/points` | 同名；**数据已与原始压缩包做 MD5 校验，完全一致**（40 张图 + 20 个真值文件） |
| `demo_S08.png` | 未入库（示例图） |

> 旧版 `project2/` 文件夹里还出现过 `run_submission.py`、`evaluate_train.py`、`check_landmarks.py`、
> `执行方案_P2.md` 和 `__pycache__/` —— **这些都不在原始压缩包里**，是后来附加的文件（来源不明）。
> 我们把它们收在 `tools/official/` 和 `docs/助教的执行方案.md`，**只作参考**，不是助教原始材料，也不参与评测。

**提交时只需打包 `demo/` 文件夹**，命名 `proj2_队长姓名_学号.zip`。

---

## 文档地图

| 你想…… | 看这个 |
|---|---|
| 知道这个项目在做什么、五步流程 | [讲解/01-项目总览](docs/讲解/01-项目总览.md) |
| 搞懂 ③ 特征点这一块 | [讲解/02-我的部分](docs/讲解/02-我的部分.md) |
| 从零补图像处理基础 | [讲解/03-知识手册](docs/讲解/03-知识手册.md) |
| 附加资料：执行方案（不在原始压缩包内，含评分口径推测） | [助教的执行方案](docs/助教的执行方案.md) |
| 数据来源（FIRE）与文献对标 | [数据集来源与对标](docs/数据集来源与对标.md) |
| 2026-12-23 A/B 更新解读与我的复测 | [更新解读_AB](docs/更新解读_AB_20261223.md) |
| 每次修改的版本记录（时间线） | [实验记录](docs/实验记录.md) |
| 交给外部 GPT 的任务说明 | [GPT 辅助](docs/GPT辅助.md) |
| 20 对每一步的结果图（jpg，直接打开） | `reports/pipeline/<配对>/` |
| 三种尝试（逐代曲线与逐对变化图，png） | `reports/attempts/<尝试>/` |
| 每种尝试每一代提取出的点（jpg） | `reports/attempts_points/<尝试>/` |
| **各版本 20 对点图（v6 / v7 / v8，jpg）** | **`reports/versions/<版本>/`** |
| 看最终成绩、五模块贡献、风险 | [最终说明](docs/最终说明.md) |
| 分工、Git 流程、给 AI 的操作指南 | [团队协作](docs/团队协作.md) |
| 装环境、队长运维、打包提交 | [环境与运维](docs/环境与运维.md) |
| 历史版本、自检、结果诊断 | [过程记录](docs/过程记录.md) |
| 让 AI 助手接手写代码 | [AGENTS.md](AGENTS.md) |
| 现在全组什么进度 | [STATUS.md](STATUS.md) |

---

## 课程要求（别踩线）

1. 定量测试只交 `demo/` 里 6 个 Python 文件 + 运行说明；输入放 `demo/images`，从根目录跑 `python demo/main.py demo`。
2. 输出到 `demo/points/control_points_<id>.txt` 和 `demo/registred_images/<id>_2.<原扩展名>`（`registred` 是课程的拼写，别改）。
3. **不提交**训练图、模型、标注。
4. 定量阶段**只用传统算法**；深度学习只用于报告和答辩。
5. 压缩包命名 `proj2_队长姓名_学号.zip`，只队长提交。

