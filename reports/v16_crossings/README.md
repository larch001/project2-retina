# v16 ③ 交叉点图（按 GPT 建议：多半径稳定性 + 去 X 偏置 + 质量加权 FPS）

## 对照 GPT 的几点（哪些属实、哪些 v15 已做）

| GPT 指出的 | 情况 |
|---|---|
| 金色毛刺 = ② 的 skeleton（黄） | 属实，v13 时解释过 |
| 默认用 C、没启用 B20 | 属实（默认 `DEFAULT_METHOD="C"`）；v16 期间用 B20 骨架做了对照，见下 |
| `score = arms + 0.25·thickness` 偏 X | **属实**：v14 选出来 1311 X / 89 Y；v15 仍 948 X / 291 Y（只改了选点，没改 score） |
| 4×4 网格后按分数补点 → 扎堆 | 是 v13/v14 的问题；v15 已改成 5×5 网格 + 最远点采样 |
| MIN_SEP 28 太小 / 网格跨格没检查 | v15 已加跨格最小间距检查；v16 仍 28，但由加权 FPS 控制 |
| 中间其实有候选 | 属实；v15/v16 中心 <300px 选了 8–12 个/图 |
| 半径 8 圆环 arms 可能是假的 | 属实；v16 把半径 6/8/10/15 四个环的一致性作为"结构稳定性"进入评分 |
| 带质量权重的 FPS | v16 采用：S_i = 0.45·Q_i + 0.55·D_i |

## v16 改动（`demo/feature_extraction.py`）

- **不再用 arms 当分数**。新 quality（0–1）：
  `Q = 0.4·norm(thickness) + 0.4·norm(stability) + 0.2·norm(contrast)`
  - stability = 半径 6/8/10/15 四个环上分支数与 r=8 相同的比例
  - thickness = distanceTransform（血管粗细）；contrast = 环(r=12) 平均亮度 − 中心亮度
- **选点 = 带质量权重的最远点采样**（`_select`）：
  `S_i = α·Q_i + (1−α)·D_i`，α=0.45，D 归一化到 [0,1]；先选质量最高，再迭代；
  仍保底分叉点 30 个 + 端点/其它明显点 ≤5 个，全部 **1400/1400 在 skeleton & vessels 上**。
- 其它（`_other_candidates`、主方向、SIFT 128 维、`BORDER_MARGIN=40`）不变。

## 结果（`../v16_crossings_summary.csv`）

- 1400 点：**X 交叉 520 + Y 分叉 718 + 其它端点 162**
  （v15：X 948 / Y 291 / 其它 161 → **Y 从 21% 升到 51%**，去掉了 X 偏置）
- 中心 <300px：**8–12 个/图，平均 10.35**（v15 是 6–12、均值 9.5）
- 全部 1400 在 skeleton / vessels 上；pytest 20 passed
- **配准仍然不行**：用 `main.match` 跑 20 对 → **13/20 能出 ≥4 对（7 对 Too few matches）**，
  有结果的 after_px 平均 **863.4 px**（v15 是 15/20、405.8 px）→ 对上的大多是错的。
- B20 对照（4 对）：B20 骨架 + v16 选点 → S19 Too few matches、S08 match6/inl4/211.5px、
  S54 4/4/9048px、S71 Too few matches；C 同样 4 对：S19 142.6、S08 450.2、S54/S71 Too few。
  **换 B20 没救回来**（B20 候选 149–274 个，其 Y 居多，选出来 26–29 个 Y / 3–4 个 X）。

## 图

- `<pair>_crossings.jpg`：左=image_1，右=image_2，底图=②着色（血管红/骨架黄）
- 青圈 = X 交叉、绿圈 = Y 分叉、品红圈 = 其它(端点)
- `<pair>_1_zoom.jpg` / `<pair>_2_zoom.jpg`：每个点 280×280 放大
- 生成：`extras/make_v16_crossings.py`；汇总：`extras/summary_v16_crossings.py`
- 旧版：`../v15_crossings/`、`../v14_crossings/`、`../step3_crossings/`
