# 给队友 AI 的操作说明（直接改我们的仓库）

> 读者：**队友的 AI 助手**（Cursor / Copilot / Claude / 通义 / 豆包 等）。
> 人类队友可以先看 `docs/团队分工.md`，这份是给 AI 执行用的。

---

## 0. 先搞清楚：你不是在改别人的仓库

仓库 `https://github.com/larch001/project2-retina` 是**团队仓库**，
你已经以协作者（collaborator）身份被加入，**不需要 fork，也不需要新建一个自己的仓库**。

```
❌ 错误做法：fork 到自己账号 → 改 → 提 PR 回主仓库
✅ 正确做法：clone 主仓库 → 在自己账号下建分支 → push 到主仓库 → 开 PR
```

两者最后的 PR 长得一样，但 fork 会让你的提交历史脱离团队，合并时容易冲突。

---

## 1. 第一次配置（只做一次）

### 1.1 装工具

```powershell
winget install --id Git.Git -e --source winget
winget install --id astral-sh.uv -e --source winget
```

装完**关掉终端重开**，否则 `git` 找不到。

### 1.2 配代理（国内必需）

```powershell
git config --global http.https://github.com.proxy http://127.0.0.1:7897
```

端口按实际代理软件改（Clash 7897，v2rayN 10809）。
**代理没开时，push 会立刻报 `Failed to connect ... port 7897`，不是网络慢。**

### 1.3 配身份

```powershell
git config --global user.name "你的名字"
git config --global user.email "你的GitHub邮箱"
```

### 1.4 克隆并跑通

```powershell
cd E:\
git clone https://github.com/larch001/project2-retina.git
cd project2-retina
uv sync
uv run pytest -o addopts= -q          # 必须 19 passed
uv run python compare.py baseline     # 必须 20/20，after_px = 1.8938
```

**这一步不通过，后面全都不要做。** 跑出来不是 1.8938 就说明代码没拉最新。

---

## 2. 每次干活的流程

### 2.1 同步 + 建分支

```powershell
git switch main
git pull
git switch -c feat/<字母>-<模块>     # 例：feat/e-registration
```

分支名规则：`feat/a-preprocess`、`feat/b-segmentation`、`feat/c-features`、
`feat/d-matching`、`feat/e-registration`。

### 2.2 改代码

**只改你负责的那一个文件。**

| 模块 | 文件 | 负责人 |
|---|---|---|
| ① 预处理 | `demo/preprocessing.py` | 杨逸轩 |
| ② 血管分割 | `demo/segmentation.py` | 郭麟阁 |
| ③ 特征点 | `demo/feature_extraction.py` | 腊炽 |
| ④ 匹配 | `demo/matching.py` | 汤亦成 |
| ⑤ 配准 | `demo/registration.py` | 朱晨露 |

要画图、写实验脚本、批量跑对比，一律放 `extras/`——那里不属于提交物，随便写。

### 2.3 自己验证（必须做，不做不算完成）

```powershell
uv run pytest -o addopts= -q                       # 19 passed
uv run ruff check demo tests tools extras          # All checks passed!
uv run python compare.py baseline                  # 20/20, after_px 1.8938
```

三条都过，才能提交。**任何一条红，先修好再往下。**

### 2.4 提交

```powershell
git add demo/registration.py extras/你的脚本.py
git commit -m "feat(registration): 说明你改了什么"
git push -u origin feat/e-registration
```

commit 信息格式：`feat(fix|docs)(scope): 一句话`。

### 2.5 开 PR（关键一步）

push 成功后，终端会打印一个链接，类似：

```
remote: Create a pull request for 'feat/e-registration' on GitHub by visiting:
remote:      https://github.com/larch001/project2-retina/pull/new/feat/e-registration
```

打开它，填标题和说明，点 **Create pull request**。

如果终端没打印，手动拼这个地址：

```
https://github.com/larch001/project2-retina/compare/main...feat/e-registration
```

然后**在群里告诉队长**，等他把 PR 合并。

> ⚠️ **PR 不等于已经进主干。** 它只是一个"请求"。
> 队长点 Merge 之后，代码才会进入 `main`。在那之前你本地 `main` 是看不到自己的改动的。

---

## 3. 五条红线（违反要重做）

| # | 规则 | 为什么 |
|---|---|---|
| 1 | **只改自己那一个 `.py`** | 改别人的文件会制造冲突，五个人一起卡住 |
| 2 | **提交物里绝对不许读 `train/points/`** | 那是评分用的标准答案，读了就算作弊 |
| 3 | **不改函数签名** | 改了整条流水线当场崩 |
| 4 | **不用深度学习库**（torch/tf/keras/onnx） | 课程定量部分只允许传统方法 |
| 5 | **不直接推 `main`** | 有分支保护，推不上去 |

### 关于第 2 条，最容易踩

```python
# ❌ 会被判作弊：提交物里读标准答案
points = np.loadtxt('train/points/control_points_S08.txt')
```

如果你要画"匹配点 vs 人工点"的对比图，正确做法是：

```python
# ✅ 放进 extras/ 下的工具脚本，不要放进 demo/
# 而且必须在算完 H 之后再读，不能拿它反推变换
```

之前有一次提交就踩了这个坑：`demo/registration.py` 里为了画图读了 `train/points`。
虽然只是画图，但提交物里出现这个路径就会被质疑。**画图工具一律放 `extras/`。**

---

## 4. 常见报错

| 报错 | 原因 | 解决 |
|---|---|---|
| `git : 无法将"git"项识别为...` | 装完没重开终端 | 关掉重开 |
| `Failed to connect ... port 7897` | 代理没开 | 开 Clash/v2ray |
| `403` / `Permission denied` | 没被加成协作者 | 让队长加你，去邮箱点接受 |
| `! [rejected] ... fetch first` | 别人先推了 | `git pull --rebase` 再推 |
| `branch is protected` | 你在推 main | 切到自己的分支 |
| `ModuleNotFoundError: cv2` | 没装依赖 | `uv sync` |
| `19 failed` 或数字对不上 | 代码不是最新 | `git switch main && git pull` |

---

## 5. 一句话交给 AI 的提示词

把下面这段**整段复制**给你的 AI：

```
你是我的编程助手。我们在一个五人协作的仓库里做"眼底图像配准"课程项目。

【仓库】https://github.com/larch001/project2-retina （我已以协作者身份加入，不要 fork）
【我负责】模块 ⑤ 配准，只允许改 demo/registration.py
【先读】仓库根目录的 AGENTS.md 和 tests/test_contracts.py

【硬约束】
1. 只改 demo/registration.py，其他文件一律不动
2. 提交物里不许读 train/points/ 下的文件（那是评分标准答案）；
   需要画图或对比人工点时，把脚本写到 extras/ 下
3. 不许 import torch/tensorflow/keras/onnx
4. 不许改函数名、参数和返回值
5. 不许直接推 main，必须推到 feat/e-registration 分支再开 PR

【函数契约】register(a, b, x, y) -> warped, inliers, H
  a、b 是原始彩色大图；x、y 是配对点（原图坐标）
  warped 与 a 同尺寸，H 方向是 b→a

【改完必须自己验证，并把结果告诉我】
  uv run pytest -o addopts= -q        → 必须 19 passed
  uv run ruff check demo tests tools extras  → 必须全过
  uv run python compare.py baseline   → 20/20，after_px 不能高于 1.8938

【提交】
  git switch -c feat/e-registration
  git add demo/registration.py
  git commit -m "feat(registration): ..."
  git push -u origin feat/e-registration
  然后把终端打印的 PR 链接给我

如果指标变差，先别回滚，把数字告诉我一起分析。
如果你认为需要改接口或改别人的文件，停下来问我。
```

---

## 6. 队长的合并流程（给你参考）

队友看不到的部分，队长会做：

```powershell
git fetch origin
git switch -c review/xxx
git merge --no-ff origin/pr/<编号>      # 本地先试合并
uv run pytest                            # 确认不崩
uv run python compare.py baseline        # 确认指标没退步
# 在 GitHub 上点 Merge，或者用 API 合并
git switch main && git pull
```

所以你的 PR 如果**测试红**或者**指标退步**，是合不进去的。
提交前自己先跑一遍，比队长打回来快得多。