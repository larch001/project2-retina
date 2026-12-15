# B · 郭麟阁 —— ② 血管分割

> ⚠️ **初版已经写好了**，先看 [docs/初版说明.md](../初版说明.md) 里 ② 那一节（含 6 组消融数据）。
> 下面"现在的代码"描述的是原始版本；实测结论是"把骨架做干净反而变差"，原因写在初版说明里。

> 模块文件：`demo/segmentation.py`
> 函数：`segment(gray, mask) -> vessels, skeleton`
> 你的分支名：`feat/b-segmentation`

---

# 第一部分：给人看的

## 1. 你负责什么

从灰度图里把**血管**分出来，再算出血管的**骨架**（单像素宽的中心线）。

```
gray ──→ 血管二值图 vessels ──→ 骨架 skeleton
         （血管覆盖的地方 255）    （一像素宽的中心线）
```

血管骨架有两个用处：
1. 约束特征点——让关键点落在血管上（GT 点几乎都在血管上）
2. 找**分叉点**——血管分叉的地方是天然的强特征点

## 2. 现在的代码

```python
def segment(gray, mask):
    kernel   = cv.getStructuringElement(cv.MORPH_ELLIPSE, (21,21))
    response = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)   # 黑帽：突出暗的细结构
    response[mask == 0] = 0                                        # 掩膜外的不要
    _, vessels = cv.threshold(response, 0, 255, THRESH_BINARY | THRESH_OTSU)
    vessels = cv.morphologyEx(vessels, cv.MORPH_OPEN, cross3)      # 开运算去小噪点
    return vessels, skeletonize(vessels)
```

| 步骤 | 在做什么 | 参数 | 问题 |
|---|---|---|---|
| 黑帽变换 | 原图减去闭运算结果，突出比周围暗的细线 | 核 21×21 | 核大小决定了能检测多粗的血管 |
| 掩膜 | 视网膜外置零 | — | — |
| 大津法 | 自动阈值二值化 | 自适应 | 对不均匀光照敏感 |
| 开运算 | 去掉孤立噪点 | 3×3 十字 | 会切断细小血管 |
| 细化 | 腐蚀法逐层剥离，得到骨架 | 自写循环 | **慢、而且毛刺多** |

## 3. 我实测发现的问题（这就是你的切入点）

我跑了真实数据，一张图的骨架有：

- 骨架像素 **33,012**
- 分叉点 **14,618 个**

正常视网膜骨架的分叉点应该是**几百个**。14,618 个说明骨架上有**大量毛刺（spur）**——黑帽 + 大津法在背景上产生了噪声，细化之后每个噪点都变成了一个"分叉"。

**后果**：如果直接把分叉点当特征点用，相关矩阵是 14618×14618，会吃掉 800 MB 内存直接崩。

所以你的核心任务之一是：**让骨架变干净**。

## 4. 你可以做的三件事

### 任务 1（必做）：黑帽 vs Frangi 血管增强

Frangi 是基于 Hessian 矩阵特征值的血管增强滤波器，是眼底血管分割的经典方法。

```python
from skimage.filters import frangi, vesselness
response = frangi(gray / 255.0, sigmas=range(1, 8, 2), black_ridges=True)
```

**要做的对比**：黑帽 vs Frangi（不同 sigmas），比这四项：

| 指标 | 怎么算 |
|---|---|
| 血管覆盖率 | `(vessels>0).mean()`，健康范围 8%–15% |
| 骨架总长 | `(skeleton>0).sum()` |
| 分叉点数 | 3×3 邻域内邻居 ≥ 3 的骨架像素数 |
| 连通性 | 血管区域的连通域数量（越少越连续） |

### 任务 2（必做）：骨架剪枝

把长度小于 N 像素的毛刺剪掉。做法：找出所有端点（邻居数 = 1），沿骨架回溯，如果回溯 N 步内碰到分叉点，就把这条支路删掉。

**验收数字**：分叉点从 14,618 降到多少？骨架总长掉了多少？（骨架总长掉太多说明剪过头了）

### 任务 3（可选）：端到端验证

`compare.py` 里有一条 `vessels` 路线，它用血管骨架约束特征点：

```powershell
uv run python compare.py vessels
```

当前结果大约 **5.1**（略差于 baseline 的 5.01）。

你的加分点：**把这条路线的 after_px 做到 5.01 以下**，就证明你的分割是真的有用，而不只是"图好看"。

> 提示：③ 特征点那边正在换成 SIFT（已经做到 2.60）。等 C 合并之后，你的 vessels 路线会自动跟着变好，所以**在 C 合并之后再跑这条路线的最终成绩**。

## 5. 硬性要求

- `vessels`：`uint8`，值**只能**是 `{0,255}`，尺寸与 `gray` 相同
- `skeleton`：二值，尺寸相同，且 `skeleton.sum() <= vessels.sum()`（骨架不可能比血管还多）
- 不能有随机性
- 输入 `gray` 是 1200×1200，`mask` 是 0/1（也可能是 0/255，注意兼容）

## 6. 每天怎么干活

```powershell
git switch main
git pull
uv sync
git switch -c feat/b-segmentation

# 改 demo/segmentation.py
uv run pytest
uv run python compare.py baseline
uv run python compare.py vessels
uv run python tools/save_result.py vessels --by B --note "Frangi sigma 1-7"
```

想看分割效果长什么样，写个临时脚本放 `extras/`（不影响提交物）：

```python
# extras/show_vessels.py
import sys; sys.path.insert(0, 'demo')
from pathlib import Path
import cv2 as cv
from main import read_image, write_image
from preprocessing import preprocess
from segmentation import segment

p = sorted(Path('train/images').glob('*_1.jpg'))[0]
img = read_image(p)
gray, mask = preprocess(img)
vessels, skeleton = segment(gray, mask)
overlay = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
overlay[skeleton > 0] = (0, 0, 255)
write_image('extras/vessels_preview.png', overlay)
print('骨架像素', int((skeleton > 0).sum()))
```

## 7. 怎么上传到 GitHub

### 第一次（只做一次）

```powershell
winget install --id Git.Git -e --source winget
winget install --id astral-sh.uv -e --source winget
# 关掉 PowerShell 重开

git config --global http.https://github.com.proxy http://127.0.0.1:7897
git config --global user.name "郭麟阁"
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
git switch feat/b-segmentation
# ……改代码……
uv run pytest
git add demo/segmentation.py extras/
git commit -m "feat(segmentation): replace blackhat with frangi vesselness"
git push -u origin feat/b-segmentation
```

推完去 GitHub 点 **Compare & pull request** → 写清楚改了什么 → Create → 等 CI 绿 → 群里 @队长。

### 出错对照表

| 报错 | 原因 | 解决 |
|---|---|---|
| `git` 找不到 | 没重开终端 | 关掉重开 |
| `403` / `Permission denied` | 没被加成协作者 | 找队长，邮件接受邀请 |
| 卡 20 秒超时 | 没开代理 | 开 Clash |
| `rejected ... fetch first` | 别人先推了 | `git pull --rebase` |
| `ModuleNotFoundError: skimage` | 没 `uv sync` | `uv sync` |

## 8. 你的验收标准

交一张表 + 一张图：

| 方法 | 血管覆盖率 | 骨架总长 | 分叉点数 | vessels 路线 after_px |
|---|---|---|---|---|
| 黑帽 + OTSU（原始） | 11.3% | 33012 | 14618 | ~5.1 |
| Frangi | ? | ? | ? | ? |
| Frangi + 剪枝 | ? | ? | ? | ? |

图：灰度图 + 骨架叠加（红色），剪枝前后各一张。

## 9. 答辩时会被问什么

- 黑帽变换在干什么？（答：原图减去闭运算，突出比周围暗的细结构，血管正好是暗的）
- 为什么血管在眼底图里是暗的？（答：血管里是血，血红蛋白在绿光波段吸收强，所以绿通道里血管偏暗）
- 大津法是什么？（答：自动选一个阈值让类间方差最大，也就是把直方图分成两堆分得最开）
- 骨架是什么，怎么算的？（答：逐层腐蚀再减去腐蚀结果，剩下的就是不能再去掉的心线）
- 为什么会有一万多个分叉？（答：噪声产生的短毛刺，细化后每个毛刺根部都成了分叉）→ 这就是工作量
- 你怎么证明分割变好了？（答：分叉点从 14618 降到 N，覆盖率仍在健康区间，且 vessels 路线 after_px 下降）

---

# 第二部分：给 AI 看的

```
你是我在"生物医学图像处理 Project 2 眼底图像配准"项目里的编程助手。

【仓库】E:\project2-retina
【先读】仓库根目录的 AGENTS.md，再读 tests/test_contracts.py
【我负责】模块 ② 血管分割，文件 demo/segmentation.py
【函数】segment(gray, mask) -> vessels, skeleton
  - vessels: uint8, 值只能是 {0,255}，尺寸同 gray(1200x1200)
  - skeleton: 二值，尺寸同 gray，且 skeleton.sum() <= vessels.sum()
【只允许改】demo/segmentation.py。实验脚本可以放 extras/。
  其他文件一律不许动。

【禁止】
1. 不许 import torch / tensorflow / keras / onnxruntime / onnx
2. 不许改函数名、参数、返回个数
3. 不许读 train/points/（评分用的标准答案）
4. 不许用未设种子的随机数
5. 不许用 cv2.imread（中文路径失败）

【当前实现】黑帽变换(椭圆核21) → 大津法 → 开运算(3x3) → 自写腐蚀细化

【已知问题】实测一张图的骨架有 14618 个分叉点（正常应该几百个），
说明骨架毛刺极多。如果不处理，分叉点当特征点用会撑爆内存。

【我要做的三个任务】
1. 用 skimage.filters.frangi 替代黑帽，扫描 sigmas=(1,3,5,7) 等组合
2. 实现骨架剪枝：去掉长度 < N 像素的毛刺（端点回溯法）
3. 用 uv run python compare.py vessels 做端到端验证

【改完必须自己验证并汇报】
  uv run pytest                     → 5 passed
  uv run python compare.py baseline → 20/20，没有 FAILED
  uv run python compare.py vessels  → 20/20
  汇报：血管覆盖率、骨架总长、分叉点数、两个路线的 after_px

【注意】如果剪枝后骨架总长掉超过 20%，说明剪过头了，要调 N。

【需要改接口或其他文件时】停下来问我。
```

---

## 你的文件在哪

| 内容 | 路径 |
|---|---|
| 你的代码 | `demo/segmentation.py` |
| 实验脚本 | `extras/`（随便放，不影响提交物） |
| 接口测试 | `tests/test_contracts.py` |
| 通用规范 | `AGENTS.md` |
| 团队约定 | `docs/团队分工.md` |