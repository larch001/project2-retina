# Project 2｜眼底图像特征提取与配准

五人协作开发包。**主程序 1 个 + 子程序 5 个**，每人负责一个子程序，互不阻塞。

- **先看这个** → [docs/最终说明.md](docs/最终说明.md)（唯一权威说明：成绩、五个模块、复现、风险）
- 交付自检 → [docs/自检报告.md](docs/自检报告.md)（逐条可复核的清单）
- 过程记录 → [docs/初版说明.md](docs/初版说明.md)（各模块的初版与实验数据）
- **先读这个** → [START_HERE.md](START_HERE.md)（3 分钟，队员必读）
- **你是哪个模块** → [docs/团队分工.md](docs/团队分工.md)（五人分工总览）
- **你的个人任务书** → `docs/成员/` 下找你名字的那份（含"给 AI 看的"那一节）
- 队长看 → [docs/队长手册.md](docs/队长手册.md)（建仓库、合 PR、打包提交）
- 装环境 → [docs/环境配置.md](docs/环境配置.md)（15 分钟跑通）
- 分支/PR/冲突 → [docs/协作指南.md](docs/协作指南.md)
- 现在谁在干什么 → [STATUS.md](STATUS.md)
- 用 AI 写代码 → [AGENTS.md](AGENTS.md)

---

## 5 分钟跑通

```powershell
git clone https://github.com/larch001/project2-retina.git
cd project2-retina
# 把 train/ 数据解压到根目录（images 不进 git）
uv sync
uv run python tools/check_env.py
uv run pytest
uv run python compare.py baseline
```

看到 `baseline 20 / 20 [...]` 就说明环境一致了。

---

## 模块与负责人

| # | 文件 | 接口 | 负责人 |
|---|---|---|---|
| ① | `demo/preprocessing.py` | `preprocess(image) -> gray, mask` | A |
| ② | `demo/segmentation.py` | `segment(gray, mask) -> vessels, skeleton` | B |
| ③ | `demo/feature_extraction.py` | `features(gray, mask, original_shape) -> xy, desc` | C |
| ④ | `demo/matching.py` | `match(x, d, y, e) -> x_match, y_match` | D |
| ⑤ | `demo/registration.py` | `register(a, b, x, y) -> warped, inliers, H` | E |

主程序 `demo/main.py` 和评测 `compare.py` 由队长维护。**只有这 6 个 `.py` 是提交物。**

---

## 常用命令

| 想干什么 | 命令 |
|---|---|
| 队长每日例行 | `uv run python tools/leader.py` |
| 出进度曲线 | `uv run python tools/weekly.py` |
| 打包提交物 | `uv run python tools/package_submission.py --leader 姓名 --id 学号` |
| 环境自查 | `uv run python tools/check_env.py` |
| 接口测试 | `uv run pytest` |
| 跑 20 对评测（默认跳过血管分割） | `uv run python compare.py baseline` |
| 带血管分割的路线 | `uv run python compare.py vessels` |
| 看全组进度 | `uv run python tools/status.py` |
| 刷新进度板 | `uv run python tools/status.py --write` |
| 存档一次成绩 | `uv run python tools/save_result.py baseline --by A --note "改了什么"` |
| 生成提交文件 | `uv run python demo/main.py demo` |
| 代码风格 | `uv run ruff check demo tests tools` |

> 不要手动激活虚拟环境，不要用 `pip install`。加依赖用 `uv add 包名`，并把 `pyproject.toml` + `uv.lock` 一起提交。

---

## 指标怎么读

`results/*.csv` 每行一对图：

| 列 | 含义 |
|---|---|
| `inliers` | RANSAC 内点数 |
| `before_px` | 配准前 10 个人工点的平均距离（不配准的基线） |
| `after_px` | **配准后**的平均距离，这是主指标，越小越好 |
| `ssim_before` / `ssim_after` | 绿色通道缩到 512² 的 SSIM |

当前成绩（`results/baseline.csv`）：**20/20，after_px ≈ 1.94，SSIM ≈ 0.88**。
`results/reference.csv` 保留的是最初版本的成绩（5.01），用来对比进步幅度。
默认路线（跳过②）目前优于带血管分割的路线（2.06），两条都要跑、都要报。

---

## 目录

```
demo/            课程提交的 6 个 .py
compare.py       20 对评测 → results/
tests/           接口契约测试（CI 也跑）
tools/           进度板 / 成绩存档 / 环境自查 / 打包
results/         baseline.csv, vessels.csv, reference.csv, history/
train/           images(不入库) + points
docs/            环境配置 + 协作指南
STATUS.md        进度板
team.json        谁负责哪个模块
pyproject.toml   依赖与工具配置（uv）
```

---

## 课程要求（别踩线）

1. 定量测试只交 `demo/` 里 6 个 Python 文件 + 运行说明，输入放 `demo/images`，从根目录跑 `python demo/main.py demo`。
2. 输出到 `demo/points/control_points_<id>.txt` 和 `demo/registred_images/<id>_2.<原扩展名>`（`registred` 是课程的拼写，别改）。
3. **不提交**训练图、模型、标注。
4. 定量阶段**只用传统算法**；深度学习只用于报告和答辩。
5. 压缩包命名 `proj2_队长姓名_学号.zip`，只队长提交。
