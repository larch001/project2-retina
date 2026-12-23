# AGENTS.md — 这个仓库怎么改（写给 AI 助手）

> 人类先看 [README.md](README.md)（3 分钟）。
> **这份文件是给 AI 的**：读完就能动手，不需要再问人。

---

## 0. 这是什么项目

生物医学图像处理课程 Project 2：**眼底图像特征提取与配准**。

同一只眼拍两张（`S08_1.jpg` / `S08_2.jpg`），两张之间有位移、旋转、尺度差。
目标是估出一个单应矩阵 `H`，把 `_2` 变换到 `_1` 上，同时输出控制点。

流水线在 `demo/main.py` 里串起来，五个函数依次调用：

```
preprocess → segment → features → match → register
```

**唯一主指标：`after_px`** —— 把训练集给的 GT 点用估出来的 `H` 变换后，与目标点的平均距离（像素，越小越好）。

当前基线（20 对，全部成功）：

| 指标 | 当前值 | 最初版本 |
|---|---|---|
| `before_px`（不配准时） | 56.32 | 56.32 |
| `after_px` | **1.8938** | 5.0068 |
| `ssim_after` | **0.8797** | 0.8695 |

**判据：`after_px` 要低于 1.8938 才算改进。** 完整现状见 [docs/最终说明.md](docs/最终说明.md)。

---

## 1. 你只能改一个文件

| 模块 | 文件 | 函数签名 |
|---|---|---|
| ① 预处理 | `demo/preprocessing.py` | `preprocess(image) -> gray, mask` |
| ② 血管分割 | `demo/segmentation.py` | `segment(gray, mask) -> vessels, skeleton` |
| ③ 特征点 | `demo/feature_extraction.py` | `features(gray, mask, original_shape) -> xy, desc` |
| ④ 匹配 | `demo/matching.py` | `match(x, d, y, e) -> x_match, y_match` |
| ⑤ 配准 | `demo/registration.py` | `register(a, b, x, y) -> warped, inliers, H` |

**你只改自己负责的那个文件。** 其余四个模块、`demo/main.py`、`compare.py`、`tests/`、`tools/` 一律不动。

---

## 2. 硬约束（违反会导致作业不合格）

1. **禁止深度学习**：不能 import `torch` / `tensorflow` / `keras` / `onnxruntime` / `onnx`。
   定量提交物只允许传统图像处理方法。深度学习只能出现在答辩的"展望"里。
2. **禁止读取 GT 控制点**：`train/points/control_points_*.txt` **只能被 `compare.py` 用来评分**。
   任何模块内部读取它、或者拿它反推 `H` / 构造匹配，都算作弊。
3. **禁止使用外部数据或预训练模型**（定量部分）。只能用仓库里 `train/images` 的 20 对。
4. **禁止改函数签名**：函数名、参数顺序、返回个数、返回类型都不能变。改了整条流水线当场崩。
5. **禁止用 `cv2.imread` / `cv2.imwrite`**：项目路径含中文，这两个函数会返回 `None`。
   读图用 `main.read_image(path)`，写图用 `main.write_image(path, image)`。
6. **禁止改 `compare.py` 的评分逻辑**，也不能改 `main.py` 里 `read_image` 的实现来绕开规则。
7. **结果必须可复现**：不要用未设种子的随机算法。

---

## 3. 接口契约（`tests/test_contracts.py` 是权威版本）

### ① `preprocess(image) -> gray, mask`

- 输入 `image`：BGR 三通道 `uint8`，任意尺寸（实际 2912×2912）。
- 输出 `gray`：`uint8`，**尺寸必须是 1200×1200**（流水线内部统一到这个尺度）。
- 输出 `mask`：`uint8`，与 `gray` 同尺寸，取值只能是 `{0,1}` 或 `{0,255}`，且有效区域占比在 5%–95% 之间（不能全空也不能全满）。
- 现状：取绿通道 → resize 1200×1200 → `equalizeHist` → 视场掩膜（`>12` 再腐蚀 25×25）。
  掩膜覆盖率不在 5%–95% 时依次退回 Otsu 阈值、中心椭圆，保证契约永远成立。

### ② `segment(gray, mask) -> vessels, skeleton`

- 输入是 ① 的输出。
- `vessels`：`uint8`，取值 **只能是 `{0,255}`**，与 `gray` 同尺寸。
- `skeleton`：二值，与 `gray` 同尺寸，且 `skeleton.sum() <= vessels.sum()`（骨架不可能比血管还多）。
- 现状：支持 A–J 十种组合（增强 × 清理 × 细化 × 阈值），默认 `C` =
  黑帽（椭圆核 21）+ 连通域清理（≥50 px）+ zhang 细化 + OTSU。
  默认方法由模块常量 `DEFAULT_METHOD` 决定（不读环境变量），
  ⚠️ **改默认值会让全组数字变化**，③ 的分叉点依赖它。

### ③ `features(gray, mask, original_shape) -> xy, desc`

- `original_shape` 是**原图**的 `image.shape`（例如 `(2912, 2912, 3)`）。
- `xy`：`float` 的 `(N, 2)`，**必须是原图坐标系**（不是 1200×1200 坐标系），列顺序 `(x, y)`。
  内部在 1200×1200 上做检测，输出前要换算回去：`(xy + 0.5) * 原宽高 / 1200 - 0.5`。
- `desc`：`float32` 的 `(N, D)`，行数必须等于 `len(xy)`，**每行必须是 L2 归一化**（`norm == 1 ± 1e-3`），这样点积就等于归一化相关。
- 全部数值必须有限（不能有 `nan` / `inf`）。
- 现状：`SIFT_create(nfeatures=4000)` 的强响应点 + 血管骨架分叉点（按 10 像素网格去重），
  两路都用 SIFT `compute` 算描述子，再统一归一化到单位长度（OpenCV 原始范数约 512）。
  ⚠️ 分叉点来自 ② 的骨架，所以 ② 的实现会直接影响 ③ 的指标。

### ④ `match(x, d, y, e) -> x_match, y_match`

- 输入是两张图的 `(xy, desc)`。
- 输出两个 `(M, 2)` 的 `float` 数组，**一一对应**、行数相同、`M >= 4`（少于 4 对估不出单应）。
- 自己和自己匹配必须全中（见 `test_match_contract`）。
- 现状：分块计算相似度矩阵（每块 256 行，省内存）→ 双向一致 + 阈值 0.65 →
  全局仿射预筛 → 四象限局部仿射精筛，最多保留 600 对匹配。

### ⑤ `register(a, b, x, y) -> warped, inliers, H`

- `a`、`b` 是原始 BGR 图（**大图，不是 1200×1200**）。
- `warped`：与 `a` 同 shape 的 `uint8`，是把 `b` 变换到 `a` 的结果。
- `inliers`：`(K, 4)` 的 `float`，每行是 `[x_a, y_a, x_b, y_b]`（内点对）。
- `H`：`float64` 的 `(3, 3)`，方向是 **`b` → `a`**（`warpPerspective(b, H, ...)` 得到 `warped`）。
- 现状：`cv.findHomography(y, x, cv.USAC_MAGSAC, 10)`（先 `cv.setRNGSeed(0)`）→ `warpPerspective`。

---

## 4. 命令（Windows / PowerShell）

```powershell
uv sync                                  # 装依赖（一次就够）
uv run pytest                            # 19 个测试（5 契约 + 14 分割），必须全绿
uv run python compare.py baseline        # 20 对评测，产出 results/baseline.csv
uv run python compare.py vessels         # 换一条路线（用血管骨架约束特征点）
uv run python tools/check_env.py         # 环境自检
uv run python tools/save_result.py baseline --by A --note "改了什么"
```

想单独跑一对图、看中间结果长什么样：

```powershell
mkdir demo\images -Force
copy train\images\S08_1.jpg demo\images\
copy train\images\S08_2.jpg demo\images\
uv run python demo/main.py demo          # 输出到 demo/points/ 和 demo/registred_images/
                                          # 每对控制点默认自动输出 20-50 个（按可靠点数决定）
uv run python demo/main.py demo --max-points 0   # 要全部内点时
```

> ⚠️ **绝对不要**把 `train` 当参数跑：`python demo/main.py train` 会把结果写进 `train/points/`，
> **覆盖掉 GT 控制点**。万一手滑了，用 `git checkout -- train/points` 恢复。

改完自己的模块，如果想让所有人都按你的路线评测，就在 `compare.py` 里加一个 `mode`（**只在 PR 里改，并且先说清楚**）。

---

## 5. 工作流

```powershell
git switch main
git pull
git switch -c feat/c-features      # 字母换成你的模块字母
# 改代码
uv run pytest
uv run python compare.py baseline
git add demo/feature_extraction.py results/
git commit -m "feat(features): use ratio test in descriptor matching"
git push -u origin feat/c-features
```

- 分支名：`feat/<字母>-<模块>`，例如 `feat/c-features`。
- commit 信息用英文、小写、祈使句，`feat/fix/docs/chore(scope): ...`。
- 推上去开 PR 到 `main`。**CI 必须绿**（跑 `uv sync --frozen` + `pytest` + `ruff`）。
- `main` 有分支保护，只有队长能直推。

---

## 6. 改完必须交出的三样东西

1. `uv run pytest` → 全绿（当前 19 passed）
2. `uv run python compare.py baseline` → 贴出 `20 / 20 [...]` 那一行，**并说明 `after_px` 从多少变成多少**
3. `uv run python tools/save_result.py baseline --by <字母> --note "<一句话>"`

> **判定标准**：`after_px` 变小是改进，变大就是回退。
> 涨超过 0.3 px 必须回滚或说明原因（比如"只在 18 对上成功"）。
> 如果 20 对里有任何一对 `FAILED`，这条改动不能合。

---

## 7. 现在是什么实现，可以往哪改

| 模块 | 当前实现 | 可能的改进方向 |
|---|---|---|
| ① 预处理 | 绿通道 + 全局直方图均衡 + 腐蚀 25 掩膜 + 覆盖率兜底 | 光照不均校正（sigma 扫描）；CLAHE 已试过更差，不必再试 |
| ② 分割 | 黑帽 + 连通域清理 + zhang 细化（默认 C） | Frangi 用分位数阈值重试；Gabor 多方向；保留 A–J 对比表 |
| ③ 特征点 | SIFT 4000 + 血管分叉点融合 | SURF/ORB 对比；关键点数量与耗时权衡；描述子降维换速度 |
| ④ 匹配 | 分块互检 + 全局仿射 + 四象限局部仿射 | ratio test 在 SIFT 上已证明无效，不必再试 |
| ⑤ 配准 | MAGSAC 阈值 10 | 单应 vs `estimateAffinePartial2D`；迭代精化 |

**关键事实**：GT 控制点几乎都落在血管上（离血管骨架 2–7 px）。所以"把特征点约束到血管上"通常是提升最大的方向——②和③配合得好，`after_px` 会明显下降。

---

## 8. 提交前自查清单

- [ ] 只改了自己那一个 `.py`
- [ ] 函数签名一个字没动
- [ ] `uv run pytest` 全绿（当前 19 passed）
- [ ] `compare.py baseline` 20/20，没有 FAILED
- [ ] `after_px` 没变差（变好就贴数字）
- [ ] 没有 import 深度学习库
- [ ] 没有偷读 `train/points/`
- [ ] commit 信息说清楚改了什么
- [ ] 推上去了，PR 开了

---

## 9. 直接把这段话粘给你的 AI

> 先读仓库根目录的 `AGENTS.md`，再读 `tests/test_contracts.py`。
> 我负责模块 **③特征点**，只允许改 `demo/feature_extraction.py`。
> 约束：不许用深度学习库、不许读 `train/points/`、不许改函数签名、不许改其他文件。
> 改完必须跑 `uv run pytest` 和 `uv run python compare.py baseline`，把 `after_px` 的前后对比告诉我。
> 如果你觉得需要改接口，停下来问我，不要自己改。

（把"③特征点"换成你自己的模块；如果想改别的模块，先确认那个文件没人负责。）

---

## 10. 卡住了怎么办

| 现象 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: cv2` | 没跑 `uv sync` | `uv sync` |
| `IOException: 文件不存在` | `train/images` 没解压 | 看 `docs/环境与运维.md` 第 5 节 |
| `No corners` / `Too few matches` | 你的模块没产出足够结果 | 放宽阈值，但别放宽到 20 对里出现 FAILED |
| `git push` 卡住 20 秒 | 没开代理 | 开 Clash，见 `docs/环境与运维.md` |
| 中文乱码 | 控制台是 GBK | 用 Windows Terminal，或 `chcp 65001` |
| 不知道别人在干什么 | — | 看 `STATUS.md` |

---

## 11. 文件地图

| 文件 | 作用 | 谁能改 |
|---|---|---|
| `demo/main.py` | 主程序，串流水线 | 队长 |
| `compare.py` | 20 对评测，出 CSV | 队长 |
| `tests/test_contracts.py` | 接口契约，5 个测试 | 队长 |
| `demo/*.py`（五个） | 五个模块 | 各模块负责人 |
| `tools/*.py` | 队长用的工具（状态、打包、曲线） | 队长 |
| `docs/*.md` | 文档 | 队长 |
| `team.json` | 谁负责哪块 | 队长 |
| `STATUS.md` | 进度板 | 自动生成 |
