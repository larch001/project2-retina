# D · 汤亦成 —— ④ 匹配

> ✅ **初版已经写好了**（双向一致 + 位移护栏），数据见 [docs/初版说明.md](../初版说明.md) 里 ④ 那一节。
> 下面"现在的代码"描述的是原始版本，现在已经多了护栏。

> 模块文件：`demo/matching.py`
> 函数：`match(x, d, y, e) -> x_match, y_match`
> 你的分支名：`feat/d-matching`

---

# 第一部分：给人看的

## 1. 你负责什么

两张图各自找出了 N 个关键点、各有一组描述子。你的任务是**判断哪些点是一对**。

这是整条流水线里**最容易出错**的一环：配错一对不会报错，但会把变换矩阵带偏，20 对图的平均误差直接上升。

## 2. 现在的代码（13 行）

```python
def match(x, d, y, e):
    corr = cv.gemm(d, e, 1, None, 0, flags=cv.GEMM_2_T)   # 相关矩阵 N×N
    j = corr.argmax(1)                                     # 每行找最相似的那个
    i = np.arange(len(x))
    keep = (corr.argmax(0)[j] == i) & (corr[i, j] > 0.65)  # 双向一致 + 分数阈值
    if keep.sum() < 4:
        raise ValueError('Too few matches')
    return x[keep], y[j[keep]]
```

拆成三步：

| 步 | 做什么 | 问题 |
|---|---|---|
| `gemm` | 算所有点对的相似度，得到 N×N 矩阵 | 描述子已单位化，所以点积 = 余弦相似度 |
| `argmax` | 每个点找最像的那个 | **单向**，很可能撞车：多个点匹配到同一个目标 |
| 双向一致 + 0.65 | 互相是对方的最优，且分数够高 | 阈值是**写死的 0.65**，对不同图不一定合适 |

## 3. 我实测的一个重要发现（先告诉你，省得白干）

我测了两种匹配策略在两种特征点下的效果：

| 特征 | 匹配策略 | 内点 | after_px |
|---|---|---|---|
| 角点 | 现状（互检 0.65） | 136 | 5.0068 |
| 角点 | **+ ratio test** | 143 | **4.0446** |
| SIFT | 现状（互检 0.65） | 294 | 2.5974 |
| SIFT | + ratio test | 294 | 2.5974（**完全没变化**） |

结论：

- **在角点上，ratio test 有效**（5.01 → 4.04，提升 19%）
- **在 SIFT 上，ratio test 完全无效**：SIFT 描述子区分度太高，最优解和第二优的差距本来就很大，ratio test 一个都不拒绝

而 C（队长）已经把 ③ 换成 SIFT 了，所以**你的主战场不是 ratio test**，见下面。

## 4. 你该做的三个方向

### 方向 1（推荐）：自适应阈值

现在的 `0.65` 是拍脑袋的常数。但不同图像对的最佳阈值不一样——有的图两张之间曝光差别大，整体分都低。

改成按**这一对图自己的分数分布**定阈值，比如：

```python
scores = corr[i, j]                       # 双向一致的那些匹配的分数
thr = max(0.5, np.percentile(scores, 30)) # 丢掉最低的 30%
keep &= scores > thr
```

或者更简单：只保留分数最高的 **K** 个匹配（K 固定，比如 300）。

**验要做**：扫一遍 0.55 / 0.60 / 0.65 / 0.70 / 0.75，以及 top-K = 200/300/500，画一张"阈值 vs after_px"的曲线。

### 方向 2：空间一致性预筛

同一只眼的两张图，整体位移不会太大（训练集里 10–30 像素）。如果一对匹配的空间偏移远远超过这个范围，大概率是错配。

做法：先算所有匹配的位移向量，取中位数作为粗估平移 `t`，然后剔除 `|(xb - xa) - t| > 50` 的匹配。

> 注意：坐标单位是**原图坐标**（约 2912），不是 1200。位移在 1200 尺度上是 10–30，换算到原图约 25–75 像素。阈值要按原图尺度定。

### 方向 3：限制每个点只被抢一次

现在虽然做了双向一致，但仍可能出现"多个点匹配到同一目标"。可以在 argmax 之后加一步贪心去重：按分数从高到低，每个目标点只保留一个源点。

## 5. 硬性要求

- 输入：`x, d` 是第一张图的点和描述子，`y, e` 是第二张图的
- 输出：`x_match (M,2)`、`y_match (M,2)`，**行数相同且一一对应**、`M >= 4`
- 少于 4 对时抛 `ValueError`（这是约定，`register` 需要至少 4 对）
- **自己和自己匹配必须全中**：`match(xy, desc, xy, desc)` 的结果排序后要能和原坐标对上（测试会卡）
- 不能有随机性

## 6. 每天怎么干活

```powershell
git switch main
git pull
uv sync
git switch -c feat/d-matching

# 改 demo/matching.py
uv run pytest
uv run python compare.py baseline
uv run python tools/save_result.py baseline --by D --note "adaptive threshold p30"
```

**注意**：你的改动效果依赖于 ③ 是什么特征点。C 合并 SIFT 之后，你的实验要在新代码上重跑。

## 7. 怎么上传到 GitHub

### 第一次（只做一次）

```powershell
winget install --id Git.Git -e --source winget
winget install --id astral-sh.uv -e --source winget
# 关掉 PowerShell 重开

git config --global http.https://github.com.proxy http://127.0.0.1:7897
git config --global user.name "汤亦成"
git config --global user.email "你的GitHub邮箱"

cd E:\
git clone https://github.com/larch001/project2-retina.git
cd project2-retina
uv sync
uv run python compare.py baseline
```

看到 `baseline 20 / 20 [...] after_px 5.01` 才继续。

### 日常

```powershell
git switch main
git pull
git switch feat/d-matching
# ……改代码……
uv run pytest
uv run python compare.py baseline
git add demo/matching.py
git commit -m "fix(matching): use percentile threshold instead of fixed 0.65"
git push -u origin feat/d-matching
```

推完去 GitHub 点 **Compare & pull request** → Create → 等 CI 绿 → 群里 @队长。

### 出错对照表

| 报错 | 原因 | 解决 |
|---|---|---|
| `git` 找不到 | 没重开终端 | 关掉重开 |
| `403` / `Permission denied` | 没被加成协作者 | 找队长 |
| 卡 20 秒 | 没开代理 | 开 Clash |
| `rejected ... fetch first` | 别人先推了 | `git pull --rebase` |
| `Too few matches` | 你的阈值太严 | 放宽，但要保证 20 对都不失败 |

## 8. 你的验收标准

一张表 + 一条曲线：

| 策略 | 平均匹配数 | 平均内点 | 内点率 | after_px |
|---|---|---|---|---|
| 现状（互检 0.65 + 位移护栏） | 1666 | 1184 | 71% | 1.9362 |
| 自适应阈值 | ? | ? | ? | ? |
| + 空间一致性 | ? | ? | ? | ? |

曲线：阈值（0.55–0.75）vs after_px。

**你的核心指标是"内点率"**（内点数 / 匹配数）。内点率越高，说明你送进 RANSAC 的匹配越干净，这是匹配模块的直接贡献。

## 9. 答辩时会被问什么

- 为什么用点积算相似度？（答：描述子已经单位化了，点积就等于余弦相似度，值域 [-1,1]）
- 双向一致（mutual check）解决什么问题？（答：单向 argmax 会撞车，多个点抢同一个目标；互检要求互为最优）
- ratio test 是什么？为什么在 SIFT 上没用？（答：最优/次优比 < 0.75 才保留；SIFT 的最优与次优差距本来就大，所以几乎不拒绝任何匹配）
- 为什么阈值不能写成常数？（答：不同图像对的分数分布不同，固定阈值在部分图上过严、部分图上过松）
- 内点率提高了但 after_px 没降，怎么回事？（答：匹配数量减少后，RANSAC 的样本变少，可能反而变差——要一起看）

---

# 第二部分：给 AI 看的

```
你是我在"生物医学图像处理 Project 2 眼底图像配准"项目里的编程助手。

【仓库】E:\project2-retina
【先读】AGENTS.md，再读 tests/test_contracts.py
【我负责】模块 ④ 匹配，文件 demo/matching.py
【函数】match(x, d, y, e) -> x_match, y_match
  - x,d：图1 的坐标(N,2)和描述子(N,D)；y,e：图2 的
  - 返回 M>=4 对、行数相同、一一对应
  - 少于 4 对抛 ValueError
  - 自己和自己匹配必须全中（test_match_contract 会测）
【只允许改】demo/matching.py。实验脚本放 extras/。

【禁止】torch/tensorflow/keras/onnxruntime/onnx；改签名；读 train/points/；未设种子的随机数。

【当前实现】cv.gemm 算相关矩阵 → 行 argmax → 双向一致检查 → 固定阈值 0.65

【重要背景】
实测：ratio test 在角点上有效（5.01→4.04），但在 SIFT 上完全无效（内点数不变）。
现在 ③ 已经换成 SIFT(nfeatures=2500)，所以不要只加 ratio test，要往这几个方向走：
1. 自适应阈值（分位数 / top-K）替代固定 0.65
2. 空间一致性预筛（先估粗平移，剔除偏移过大的匹配）
3. 贪心去重（每个目标点只保留一个源点）
注意坐标是【原图坐标】(约2912)，不是 1200 尺度。

【改完必须验证并汇报】
  uv run pytest                     → 5 passed
  uv run python compare.py baseline → 20/20，不能有 FAILED
  汇报：平均匹配数、平均内点数、内点率、after_px（当前基线 1.9362）

【如果 after_px 变差但内点率变好】说明匹配太少了，RANSAC 样本不够，要放宽阈值。
```

---

## 你的文件在哪

| 内容 | 路径 |
|---|---|
| 你的代码 | `demo/matching.py` |
| 接口测试 | `tests/test_contracts.py` |
| 通用规范 | `AGENTS.md` |
| 团队约定 | `docs/团队分工.md` |