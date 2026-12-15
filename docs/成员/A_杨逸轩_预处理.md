# A · 杨逸轩 —— ① 预处理

> ⚠️ **初版已经写好了**，先看 [docs/初版说明.md](../初版说明.md) 里 ① 那一节（含 5 组消融数据）。
> 下面"现在的代码"描述的是原始版本，现在的实现已经参数化，以初版说明为准。

> 模块文件：`demo/preprocessing.py`
> 函数：`preprocess(image) -> gray, mask`
> 你的分支名：`feat/a-preprocess`

---

# 第一部分：给人看的

## 1. 你负责什么

把一张 2912×2912 的彩色眼底图，变成流水线后面几步能用的一张**统一的灰度图**和一个**视场掩膜**。

- 灰度图：眼睛是红的，但血管在**绿通道**里对比度最高，所以取绿通道。
- 掩膜：眼底图是圆的，四角是黑的。掩膜标出"哪些像素是视网膜"，后面的特征点只在掩膜里找。

## 2. 现在的代码（一共 9 行，逐行看懂）

```python
def preprocess(image):
    green = cv.resize(image[:,:,1], (1200,1200), interpolation=cv.INTER_AREA)
    mask  = cv.erode((green > 12).astype('uint8'), np.ones((25,25), np.uint8))
    return cv.equalizeHist(green), mask
```

| 行 | 在做什么 | 注意点 |
|---|---|---|
| `image[:,:,1]` | 取绿通道（BGR 的第 1 个） | 这是眼底图的常规做法，血管在绿通道吸收最强 |
| `cv.resize(..., (1200,1200))` | 统一缩放到 1200×1200 | **后面所有模块都在这个尺度上工作** |
| `green > 12` | 亮度大于 12 算视网膜 | 阈值 12 是拍脑袋定的 |
| `erode(..., 25×25)` | 向内腐蚀 25 像素，避开边缘黑边 | **腐蚀太狠会切掉真实血管** |
| `equalizeHist` | 全局直方图均衡 | 眼底图中心亮、边缘暗，全局均衡容易把边缘过曝 |

## 3. 你可以改什么（三个方向，任选，做透一个就够）

### 方向 1（推荐）：CLAHE 代替 equalizeHist

全局均衡对整张图用同一条曲线；CLAHE 是分块自适应，对"中心亮边缘暗"的眼底图更合适。

```python
clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
gray = clahe.apply(green)
```

**要做的对比**：`equalizeHist` vs `CLAHE(clip 1.0/2.0/4.0)`，四行数字。

### 方向 2：掩膜做得更准

现在是"亮度 > 12 再腐蚀 25"。问题：
- 阈值 12 太低，噪点也会被算成视网膜
- 腐蚀 25×25 太大，视网膜边缘被切掉一圈

改法：大津法（`cv.threshold(..., cv.THRESH_OTSU)`）自动定阈值 → 形态学闭运算补洞 → 取最大连通域 → 只腐蚀 5×5。

**要报告的**：掩膜覆盖率（现在约 65%），以及"切掉了多少真实血管"。

### 方向 3：光照不均校正

用大核高斯模糊估计背景，再做除法归一化：

```python
background = cv.GaussianBlur(green, (0, 0), 25)
flat = cv.divide(green, background + 1, scale=128)
```

## 4. 硬性要求

- `gray` 必须是 `uint8`、**尺寸正好 1200×1200**
- `mask` 必须是 `uint8`，值只能取 `{0,1}` 或 `{0,255}`
- `mask` 有效区域占比必须在 **5% ~ 95%**（测试会卡这个，别搞成全黑或全白）
- 不能有随机性（同一张图两次调用结果必须一样）

**注意**：预处理是流水线的第一环，你改什么，A 后面四个人全部受影响。所以每改一次都要跑完整评测看 `after_px`。

## 5. 每天怎么干活

```powershell
git switch main
git pull
uv sync
uv switch -c feat/a-preprocess      # 第一次才需要，之后直接 git switch feat/a-preprocess

# 改 demo/preprocessing.py
uv run pytest                        # 5 个测试必须全绿
uv run python compare.py baseline    # 看 after_px
uv run python tools/save_result.py baseline --by A --note "CLAHE clip 2.0"
```

## 6. 怎么上传到 GitHub

### 第一次（只做一次）

**第 1 步：装 git 和 uv**

```powershell
winget install --id Git.Git -e --source winget
winget install --id astral-sh.uv -e --source winget
```
装完**关掉 PowerShell 重开**。

**第 2 步：配代理（国内必须）**

```powershell
git config --global http.https://github.com.proxy http://127.0.0.1:7897
```
端口按你的代理软件改（Clash 默认 7897，v2ray 是 10809）。

**第 3 步：配身份**

```powershell
git config --global user.name "杨逸轩"
git config --global user.email "你的GitHub邮箱"
```

**第 4 步：克隆**

```powershell
cd E:\
git clone https://github.com/larch001/project2-retina.git
cd project2-retina
```

**第 5 步：装依赖、跑基线**

```powershell
uv sync
uv run python tools/check_env.py
uv run python compare.py baseline
```

看到 `baseline 20 / 20 [...] after_px 5.01` 就说明环境对了。**这一步不通过，别往下走。**

### 每次改完代码（日常流程）

```powershell
git switch main
git pull                                   # 先同步别人的改动
git switch feat/a-preprocess               # 切回你的分支

# ……改 demo/preprocessing.py……

uv run pytest                              # 必须 5 passed
uv run python compare.py baseline          # 记下 after_px

git add demo/preprocessing.py
git commit -m "feat(preprocess): use CLAHE instead of equalizeHist"
git push -u origin feat/a-preprocess
```

推送成功后打开 GitHub 页面，会看到一个黄色的 **Compare & pull request** 按钮：

1. 点它 → 标题写清楚改了什么 → **Create pull request**
2. 等 CI 变绿（大约 1 分钟，页面上会有个 ✅）
3. 群里 @队长，让他合并

### 出错对照表

| 报错 | 原因 | 解决 |
|---|---|---|
| `git: 无法将"git"项识别为...` | 没重开终端 | 关掉 PowerShell 重开 |
| `Permission denied (publickey)` 或 `403` | 没被加进协作者 | 找队长加你，邮件里点接受 |
| `Could not resolve host` / 卡 20 秒 | 没开代理 | 开 Clash，或检查上面的 proxy 配置 |
| `! [rejected] ... fetch first` | 别人先推了 | `git pull --rebase` 再推 |
| `Updates were rejected because the branch is protected` | 你在 main 上 | 切到自己的分支再推 |
| `ModuleNotFoundError: cv2` | 没 `uv sync` | `uv sync` |

## 7. 你的验收标准

做完时，你要能交出一张表：

| 方案 | after_px | SSIM | 掩膜覆盖率 |
|---|---|---|---|
| equalizeHist（原始） | 5.0068 | 0.8695 | 65% |
| CLAHE clip=2.0 | ? | ? | 65% |
| CLAHE clip=4.0 | ? | ? | 65% |

以及两组对比图：灰度图 + 掩膜叠加图。

## 8. 答辩时会被问什么

- 为什么取绿通道，不取红或蓝？（答：血管在绿通道吸收最强，对比度最高）
- 为什么统一到 1200×1200？（答：统一尺度才能让后面模块用固定窗口；原图分辨率太高，特征点太密）
- 掩膜为什么要腐蚀？（答：避开视网膜边缘的黑边和高光，否则特征点会落在假的边界上）
- 全局均衡和 CLAHE 的区别？（答：全局一条曲线，CLAHE 分块 + 限幅，能压住噪声又能提亮局部）
- 你怎么证明改了之后更好？（答：同一批 20 对图，after_px 从 X 降到 Y）

---

# 第二部分：给 AI 看的

把下面这段**整段复制**给你的 AI 助手（Cursor / Copilot / Claude / 通义 / 豆包都行），它就知道该干什么了。

```
你是我在"生物医学图像处理 Project 2 眼底图像配准"项目里的编程助手。

【仓库】E:\project2-retina（如果路径不同，问我在哪）
【先读】仓库根目录的 AGENTS.md，再读 tests/test_contracts.py
【我负责】模块 ① 预处理，文件 demo/preprocessing.py
【函数】preprocess(image) -> gray, mask
  - gray: uint8, 尺寸必须正好 (1200, 1200)
  - mask: uint8, 值只能是 {0,1} 或 {0,255}, 有效占比 5%~95%
【只允许改】demo/preprocessing.py。其他任何文件都不许动。

【禁止】
1. 不许 import torch / tensorflow / keras / onnxruntime / onnx
2. 不许改函数名、参数、返回个数
3. 不许读 train/points/ 下的文件（那是评分用的标准答案）
4. 不许用未设种子的随机数
5. 不许用 cv2.imread（中文路径会失败），需要读图用 main.read_image

【当前实现】绿通道 → resize 1200×1200 → (green>12) 再腐蚀 25×25 做掩膜 → equalizeHist

【我要做的实验】把 equalizeHist 换成 CLAHE，扫描 clipLimit = 1.0 / 2.0 / 4.0

【改完必须自己验证，并把结果告诉我】
  uv run pytest                       → 必须 5 passed
  uv run python compare.py baseline   → 必须 20/20，不能有 FAILED
  把 after_px 的前后数字列给我

【如果指标变差】不要自己回滚，把数字和我讨论；after_px 升高超过 0.3 就算回退。

【如果你认为需要改接口或其他文件】停下来问我，不要自己动手。
```

---

## 你的文件在哪

| 内容 | 路径 |
|---|---|
| 你的代码 | `demo/preprocessing.py` |
| 接口测试 | `tests/test_contracts.py` |
| 通用规范 | `AGENTS.md` |
| 团队约定 | `docs/团队分工.md` |
| 环境问题 | `docs/环境配置.md` |