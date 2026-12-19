# E · 朱晨露 —— ⑤ 配准

> ✅ **初版已经写好了**（MAGSAC++，阈值 10），数据见 [docs/初版说明.md](../初版说明.md) 里 ⑤ 那一节。
> 下面"现在的代码"描述的是原始版本，现在的估计器已经换掉。

> 模块文件：`demo/registration.py`
> 函数：`register(a, b, x, y) -> warped, inliers, H`
> 你的分支名：`feat/e-registration`

---

# 第一部分：给人看的

## 1. 你负责什么

拿到两组已经配对好的点，估出一个 **3×3 的单应矩阵 `H`**，然后用它把第二张图变换到第一张图上——这就是课程要求的最终产物 `registred_images/`。

你这一环直接产出**指标**：`after_px` 就是拿 GT 点过一遍 `H` 算出来的。你改坏了，全组指标崩；你改好了，指标直接降。

## 2. 现在的代码（11 行）

```python
def register(a, b, x, y):
    H, ok = cv.findHomography(y, x, cv.RANSAC, 6)
    if H is None:
        raise ValueError('No homography')
    good = ok.ravel().astype(bool)
    return (cv.warpPerspective(b, H, a.shape[1::-1]),
            np.c_[x[good], y[good]],
            H)
```

| 参数 | 含义 |
|---|---|
| `y, x` 顺序 | 估的是 **b→a** 的变换（后面的点在前，前面的点在后） |
| `cv.RANSAC` | 随机采样一致：每次随机抽 4 对点算一个 H，看有多少点符合，重复很多次取最好的 |
| `6` | **重投影误差阈值（像素）**，超过 6 像素的点算外点 |
| `warpPerspective` | 用 H 把 b 重采样到 a 的坐标系 |

## 3. 我实测的一条重要数据

我扫了 RANSAC 阈值（在 SIFT 特征点下）：

| 阈值 | 内点 | after_px |
|---|---|---|
| 3 | 200 | 3.3598 |
| **6（早期版本）** | 294 | **2.5974** |

**阈值调小反而更差**。原因：真实的匹配误差分布比 3 像素宽，阈值太严会把好点当成外点扔掉，剩下点太少，H 反而估不准。

这条数据对你很重要——**说明"调参"不是随便往小里调**，你需要的是系统扫描，而不是碰运气。

## 4. 你可以做的四个方向

### 方向 1（必做）：阈值扫描，画一条曲线

扫 `2, 3, 4, 5, 6, 8, 10, 12`，每个阈值记录内点数和 `after_px`，画一条曲线。
这条曲线是报告里最直观的一张图：**误差先降后升，最优点在中间**。

### 方向 2：换估计方法

OpenCV 提供了几种鲁棒估计：

```python
cv.findHomography(y, x, cv.RANSAC, 6)        # 现在用的
cv.findHomography(y, x, cv.LMEDS)            # 最小中位数，对 >50% 外点更稳
cv.findHomography(y, x, cv.USAC_MAGSAC, 6)   # 更现代的 MAGSAC++（OpenCV 4.5+）
cv.estimateAffinePartial2D(y, x, method=cv.RANSAC)  # 只估相似变换（旋转+缩放+平移）
```

**要对比的**：RANSAC / LMEDS / USAC_MAGSAC 三种，同一阈值下比 `after_px`。

### 方向 3：仿射 vs 单应

两张眼底图是同一只眼拍的，物理上接近**相似变换**（旋转 + 缩放 + 平移），严格说还带一点透视。
单应（8 自由度）更灵活，但也更容易过拟合错配。

试 `cv.estimateAffinePartial2D`（4 自由度：旋转、缩放、平移），看是不是反而更稳。
如果仿射更好，这本身就是一个很有说服力的结论——**"模型复杂度要和物理先验匹配"**。

### 方向 4：迭代精化

先用 H 把 b 变换过去，然后在变换后的图上重新匹配一次（此时残差已经很小），用新的匹配再估一次 H。

这属于"先粗后精"，工作量看着大，但对报告很加分。

## 5. 硬性要求

- `warped`：`uint8`，shape 与 `a` 完全一致
- `inliers`：`(K,4)`，每行 `[xa, ya, xb, yb]`
- `H`：`float64`，`(3,3)`，方向必须是 **b→a**
- 输入 `a, b` 是**原图**（2912×2912），不是 1200 那张
- 找不到解时抛 `ValueError`
- 不能有随机性（`RANSAC` 内部有随机，但 OpenCV 的实现是确定性的；不要自己加随机采样）

## 6. 每天怎么干活

```powershell
git switch main
git pull
uv sync
git switch -c feat/e-registration

# 改 demo/registration.py
uv run pytest
uv run python compare.py baseline
uv run python tools/save_result.py baseline --by E --note "RANSAC th=8"
```

## 7. 怎么上传到 GitHub

### 第一次（只做一次）

```powershell
winget install --id Git.Git -e --source winget
winget install --id astral-sh.uv -e --source winget
# 关掉 PowerShell 重开

git config --global http.https://github.com.proxy http://127.0.0.1:7897
git config --global user.name "朱晨露"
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
git switch feat/e-registration
# ……改代码……
uv run pytest
uv run python compare.py baseline
git add demo/registration.py
git commit -m "feat(registration): compare RANSAC and MAGSAC thresholds"
git push -u origin feat/e-registration
```

推完去 GitHub 点 **Compare & pull request** → Create → 等 CI 绿 → 群里 @队长。

### 出错对照表

| 报错 | 原因 | 解决 |
|---|---|---|
| `git` 找不到 | 没重开终端 | 关掉重开 |
| `403` / `Permission denied` | 没被加成协作者 | 找队长 |
| 卡 20 秒 | 没开代理 | 开 Clash |
| `rejected ... fetch first` | 别人先推了 | `git pull --rebase` |
| `No homography` | 内点太少，或你的阈值太严 | 放宽阈值 |

## 8. 你的验收标准

两张表 + 两条曲线：

**表 1：阈值扫描**

| RANSAC 阈值 | 平均内点 | after_px | SSIM |
|---|---|---|---|
| 2 | ? | ? | ? |
| 3 | 200 | 3.3598 | ? |
| 4 | ? | ? | ? |
| 6（早期版本，SIFT 2500 时） | 294 | 2.5974 | 0.8789 |
| 8 | ? | ? | ? |
| 10 | ? | ? | ? |

**表 2：估计方法对比**

| 方法 | 自由度 | after_px | 说明 |
|---|---|---|---|
| RANSAC + 单应 | 8 | ? | 现状 |
| LMEDS + 单应 | 8 | ? | |
| MAGSAC + 单应 | 8 | ? | |
| 相似变换（仿射） | 4 | ? | |

## 9. 答辩时会被问什么

- 单应矩阵有几个自由度，为什么是 8？（答：9 个元素，齐次坐标下差一个缩放，所以 8 个）
- 为什么至少要 4 对点？（答：8 个未知数，一对点给 2 个方程，所以 4 对）
- RANSAC 的四步是什么？（答：随机抽最小样本 → 算模型 → 统计内点 → 重复取最好，最后用全部内点重估）
- 阈值大了会怎样，小了会怎样？（答：大了外点混进来，H 被带偏；小了内点太少，H 不稳。实测最优在 6 附近）
- 为什么用单应不用仿射？（答：要看你实测的结果回答。如果仿射更好，就说"眼底成像接近相似变换，仿射参数更少更稳"）
- 内点重估是什么意思？（答：RANSAC 最后用所有内点再做一次最小二乘，比随机抽的 4 点准）

---

# 第二部分：给 AI 看的

```
你是我在"生物医学图像处理 Project 2 眼底图像配准"项目里的编程助手。

【仓库】E:\project2-retina
【先读】AGENTS.md，再读 tests/test_contracts.py
【我负责】模块 ⑤ 配准，文件 demo/registration.py
【函数】register(a, b, x, y) -> warped, inliers, H
  - a,b：原始 BGR 大图(2912x2912)
  - x,y：已配对的特征点(原图坐标)
  - 返回 warped(与a同shape,uint8)、inliers(K,4)=[xa,ya,xb,yb]、H(3,3 float64)
  - H 的方向必须是 b->a（warpPerspective(b,H,...) 得到 warped）
【只允许改】demo/registration.py。实验脚本放 extras/。

【禁止】torch/tensorflow/keras/onnxruntime/onnx；改签名；读 train/points/；自己引入未设种子的随机采样。

【当前实现】cv.findHomography(y, x, cv.RANSAC, 6) → cv.warpPerspective

【实测数据】RANSAC 阈值 3 → after_px 3.3598；阈值 6 → 2.5974。
说明阈值调小反而更差（内点被误杀，样本不足）。

【我要做的实验】
1. 阈值扫描 2/3/4/5/6/8/10/12，输出 each 的内点数 + after_px + SSIM
2. 对比 RANSAC / LMEDS / USAC_MAGSAC
3. 对比单应(8自由度) vs estimateAffinePartial2D(4自由度)
4. 可选：迭代精化（H→重投影→再匹配→再估）

【改完必须验证并汇报】
  uv run pytest                     → 5 passed
  uv run python compare.py baseline → 20/20，不能有 FAILED
  当前基线 after_px = 2.5974，不能高于这个值。

【注意】不要在函数里加随机种子或随机采样，OpenCV 的实现已经是确定性的。
```

---

## 你的文件在哪

| 内容 | 路径 |
|---|---|
| 你的代码 | `demo/registration.py` |
| 接口测试 | `tests/test_contracts.py` |
| 通用规范 | `AGENTS.md` |
| 团队约定 | `docs/团队分工.md` |