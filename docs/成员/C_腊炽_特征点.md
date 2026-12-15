# C · 腊炽 —— ③ 特征点（队长）

> 模块文件：`demo/feature_extraction.py`
> 函数：`features(gray, mask, original_shape) -> xy, desc`
> 你的分支名：`feat/c-features`
>
> 你同时是队长，日常管理看 `docs/队长手册.md`；这份文件只管你的模块。

---

# 第一部分：给人看的

## 1. 你负责什么

在灰度图上找**关键点**（血管交叉、分叉这类有辨识度的位置），并给每个点算一个**描述子**（一段能代表它周围长什么样的向量）。

描述子的作用：两张图的同一个解剖位置，描述子应该很接近；不同位置应该差别很大。**匹配就是靠描述子的相似度**。

## 2. 现在是什么实现

```python
kp = cv.goodFeaturesToTrack(gray, 1600, 0.003, 10, mask=mask, blockSize=5)  # Shi-Tomasi 角点
# 每点取 51×51 的邻域 → 缩到 15×15 → 去均值 → 归一化
```

一句话：**角点 + 降采样灰度块的相关性**。

问题在于：两张眼底图之间有旋转和尺度差。同一个角点，在第二张图里邻域内容已经转了个角度，灰度块的直接相关就对不上。

## 3. 你已经做完的事（这是你的核心成绩）

把特征点换成 **SIFT**：

```python
def features(gray, mask, original_shape):
    sift = cv.SIFT_create(nfeatures=2500)
    kp, desc = sift.detectAndCompute(gray, mask)
    if not kp:
        raise ValueError('No keypoints')
    xy = np.float32([k.pt for k in kp])
    xy = (xy + 0.5) * np.array(original_shape[1::-1]) / np.array(gray.shape[::-1]) - 0.5
    desc = desc.astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
    return xy, desc
```

**实测结果（官方口径，20 对全部成功）：**

| 方案 | 内点 | after_px | SSIM |
|---|---|---|---|
| 角点 + 51 窗口（原始） | 136 | 5.0068 | 0.8695 |
| **SIFT 2500** | **294** | **2.5974** | **0.8789** |

误差**减半**，SSIM 也涨了。

## 4. 两个必须能讲清楚的坑

### 坑 1：SIFT 描述子的范数是 512，不是 1

OpenCV 为了定点存储，把 SIFT 描述子整体放大了约 512 倍。而 `match()` 里的阈值 `>0.65` 是按"余弦相关"设的——不归一化的话，所有匹配的分数都是几万，阈值永远成立，等于没写。

归一化之后指标从 2.48 变成 2.60，但**阈值是真的在起作用了**。

这个小细节最能证明你是真做过，答辩时值得主动说。

### 坑 2：关键点不是越多越好

| 关键点数量 | after_px |
|---|---|
| 1600（角点） | 5.0068 |
| 约 7000（SIFT 不限制） | 5.18（**更差**） |
| 2500（SIFT 限制） | **2.60** |

原因：不限制的时候，SIFT 会在视网膜边缘和背景噪声上产生大量弱响应点，匹配被这些点带偏。限制到 2500 个最强响应，注意力集中在血管区。

## 5. 你还要做的：三组对比实验（报告用）

同学要的是"比较角点、分叉点和窗口大小"，你现在已经有前两组的数据了。**同一口径**（关键点统一截到 1200 个）下的实测：

| 关键点 | 窗口 | 内点 | after_px |
|---|---|---|---|
| 角点 | 31 | 65 | 7.4363 |
| **角点** | **51** | 79 | **4.5972** |
| 角点 | 71 | 82 | 6.6645 |
| **分叉点** | **31** | 78 | **3.5265** |
| 分叉点 | 51 | 91 | 4.2323 |
| 分叉点 | 71 | 93 | 4.8780 |

结论：
1. 分叉点比角点好 23%（3.53 vs 4.60）——因为 GT 点几乎都落在血管上
2. 窗口不是越大越好：角点最优 51，分叉点最优 31
3. SIFT 仍然最强（2.60）

> ⚠️ 这张表的"角点/51"是 4.5972，而官方基线是 5.0068。差别来自我把关键点统一切到 1200 个。**表内可比，不能直接和 5.0068 比**，报告里要写清这个口径。

**分叉点方案还要补一步**：现在的骨架毛刺极多，一张图能出 14,618 个分叉点，必须先去重（我是按 12 像素网格去重到 1200 个）。这一步和 B（郭麟阁）的骨架剪枝是同一个问题，你们可以合并成一节讲。

## 6. 硬性要求

- `xy`：`(N,2)` 的 float，**必须是原图坐标系**（不是 1200×1200）。换算公式：
  `(xy + 0.5) * 原图宽高 / 1200 - 0.5`
- `desc`：`(N,D)` 的 float32，行数等于 `len(xy)`，**每行必须是单位长度**（`norm ≈ 1`）
- 所有值必须有限（不能有 nan/inf）
- 自己和自己匹配必须全中（`test_match_contract` 会测）
- 不能有随机性

## 7. 验收标准

| 交付物 | 要求 |
|---|---|
| 代码 | `demo/feature_extraction.py` 用 SIFT 2500 |
| 测试 | `uv run pytest` → 5 passed |
| 指标 | `compare.py baseline` → 20/20，after_px ≈ 2.60 |
| 报告 | 三组对比表 + 窗口扫描 + 两个坑的说明 |
| 图 | 关键点叠加图（角点 vs SIFT vs 分叉点）各一张 |

## 8. 答辩时会被问什么

- SIFT 的四步是什么？（答：尺度空间极值检测 → 关键点定位与过滤 → 分配主方向 → 生成 128 维描述子）
- 为什么 SIFT 对旋转不变？（答：描述子按关键点主方向旋转对齐后再统计梯度方向直方图）
- 为什么对尺度不变？（答：在高斯差分金字塔的多个尺度上检测，关键点自带尺度）
- 为什么限制 2500 个点？（答：不限制会引入大量背景弱响应点，实测反而更差 5.18）
- OpenCV 的 SIFT 描述子范数为什么是 512？（答：定点存储放大了，必须归一化否则匹配阈值失效）
- 为什么不用深度学习？（答：这次定量要求传统方法；深度学习需要大量标注，我们只有 20 对）

---

# 第二部分：给 AI 看的

```
你是我在"生物医学图像处理 Project 2 眼底图像配准"项目里的编程助手。

【仓库】E:\LaChi\Documents\大三上\生物医学图像处理\labfinal\具体工作文件夹
【先读】AGENTS.md，再读 tests/test_contracts.py
【我负责】模块 ③ 特征点，文件 demo/feature_extraction.py
【函数】features(gray, mask, original_shape) -> xy, desc
  - gray: 1200x1200 uint8；original_shape: 原图 shape，如 (2912,2912,3)
  - xy: (N,2) float，必须是【原图坐标】，换算 (xy+0.5)*原图宽高/1200-0.5
  - desc: (N,D) float32，每行必须单位长度（norm≈1）
【只允许改】demo/feature_extraction.py。实验脚本放 extras/。

【禁止】torch/tensorflow/keras/onnxruntime/onnx；改签名；读 train/points/；cv2.imread。

【当前状态】已经用 SIFT(nfeatures=2500) + 描述子归一化，after_px 2.5974（基线 5.0068）。
注意：OpenCV 的 SIFT 描述子范数约 512，必须除以自身范数，否则 match() 的 0.65 阈值失效。

【待办】
1. 把对比组实验整理成 extras/ 下的脚本（角点 31/51/71、分叉点 31/51/71）
2. 生成关键点可视化图（角点 vs SIFT vs 分叉点叠加在原图上）
3. 尝试 sigmas / nfeatures 的进一步扫描（2000/2500/3000/4000）

【改完必须验证并汇报】
  uv run pytest                     → 5 passed
  uv run python compare.py baseline → 20/20，after_px 不能高于 2.60
```

---

## 你的文件在哪

| 内容 | 路径 |
|---|---|
| 你的代码 | `demo/feature_extraction.py` |
| 验证过的 SIFT 版本备份 | `E:\devcache\feature_extraction_sift.py` |
| 探测脚本（对比实验） | `E:\devcache\probe_matrix.py`、`probe_axis.py` |
| 接口测试 | `tests/test_contracts.py` |
| 队长职责 | `docs/队长手册.md` |