# 先读我（3 分钟）

> 你是五个模块里的**一个**。这份文件告诉你：我们在做什么、你负责哪块、每天怎么干活。
> 更细的东西在最后那张"文档地图"里，现在不用看。
>
> 🤖 **如果你用 AI 写代码**（Cursor / Copilot / Claude / 通义等）：让它先读根目录的 **[AGENTS.md](AGENTS.md)**，
> 那份文件写清了接口、禁区、验收标准，AI 读完就能直接干活，不用你再解释一遍。

---

## 1. 我们在做什么

给两张同一只眼睛的眼底照片（`<id>_1` 固定图、`<id>_2` 移动图），找出对应点，算出变换，把移动图配准到固定图上。

```
两张图 → ① 预处理 → ② 血管分割(可选) → ③ 特征点 → ④ 匹配 → ⑤ 估计变换并重采样
```

**唯一的主指标**：`results/baseline.csv` 里的 `after_px` —— 用 10 个人工点算的平均误差，越小越好。
当前基线 **5.01 px**，不配准是 56.32 px。
（现在已经做到 **1.94 px**，最初版本是 5.01。完整现状见 [docs/初版说明.md](docs/初版说明.md)。）

---

## 2. 你负责哪块

| 谁 | 文件 | 函数 | 一句话任务 |
|---|---|---|---|
| A | `demo/preprocessing.py` | `preprocess(image)` | 转灰度 + 视场掩膜，让后面几步更好做 |
| B | `demo/segmentation.py` | `segment(gray, mask)` | 把血管分出来 + 骨架 |
| C | `demo/feature_extraction.py` | `features(gray, mask, original_shape)` | 找特征点 + 算描述子 |
| D | `demo/matching.py` | `match(x, d, y, e)` | 把两张图的点配上对 |
| E | `demo/registration.py` | `register(a, b, x, y)` | 估变换 + 输出配准图 |

**你只改自己那一行对应的文件。** 别人的文件、`main.py`、`compare.py` 都不要动。

接口不能改：函数名、参数顺序、返回个数。改了整条流水线当场崩。
接口到底要返回什么，`tests/test_contracts.py` 写得很清楚——那 5 个测试就是这 5 个函数的说明书。

---

## 3. 装环境（只做一次，15 分钟）

完整步骤见 [docs/环境配置.md](docs/环境配置.md)，懒人版：

```powershell
winget install --id Git.Git -e --source winget
winget install --id astral-sh.uv -e --source winget
# 关掉 PowerShell 重开
git clone https://github.com/larch001/project2-retina.git
cd project2-retina
# 把 train/ 数据解压进来
uv sync
uv run python tools/check_env.py
```

最后一条全绿就行。看不到 `baseline 20 / 20` 就别往下走，先在群里问。

---

## 4. 每天做什么

```powershell
git switch main && git pull            # ① 先同步
uv sync                                # ② 别人可能加了依赖
git switch -c feat/c-features          # ③ 切自己的分支

# ④ 改自己的文件，然后验证
uv run pytest                          #    接口没坏
uv run python compare.py baseline      #    看 after_px 变了没
uv run python tools/save_result.py baseline --by C --note "corner 阈值 0.01"

# ⑤ 提交
git add demo/feature_extraction.py results
git commit -m "feat(features): fuse SIFT with vessel bifurcations, after_px 2.07 -> 1.94"
git push -u origin feat/c-features
# ⑥ GitHub Desktop 里点 Create Pull Request
```

打开 GitHub Desktop 的话，③～⑥ 都是点按钮，不用记命令。

---

## 5. 三条规则

1. **只改自己的文件。** 想改别人的，先在群里说。
2. **push 之前 `uv run pytest` 必须绿。** 红了就是你把接口弄坏了。
3. **每天 pull 一次、push 一次。** 没写完也 push，提交信息用 `wip:` 开头。别人能看到你在动。

---

## 6. 卡住了

| 情况 | 怎么办 |
|---|---|
| 报错看不懂 | 先跑 `uv run python tools/check_env.py`，把输出发群里 |
| 不知道函数该返回啥 | 看 `tests/test_contracts.py` 里对应的那个测试 |
| 觉得接口设计有问题 | 别自己改，开个 Issue 说清楚，队长改 `main.py` 和测试 |
| 改完 after_px 变差了 | 正常，把对比图和数据存下来，这也是答辩素材（失败分析） |
| git 冲突了 | 看 [docs/协作指南.md](docs/协作指南.md) 第 7 节，或直接喊队长 |

---

## 7. 文档地图

| 你想…… | 看这个 |
|---|---|
| 装环境、报错排查 | [docs/环境配置.md](docs/环境配置.md) |
| 分支/PR/冲突/提交规范 | [docs/协作指南.md](docs/协作指南.md) |
| 现在全组什么进度 | [STATUS.md](STATUS.md) |
| 谁负责什么 | [team.json](team.json) |
| 项目整体方案和答辩准备 | [执行方案_P2.md](../project2/执行方案_P2.md) |

---

## 8. 一句话总结

**改自己的那个函数，跑 `uv run pytest` 和 `compare.py`，每天 push，让 after_px 往下掉。**
