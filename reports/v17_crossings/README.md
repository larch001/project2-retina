# v17 ③ 交叉点图（真正启用 B20 骨架）

## 为什么有 v17

上一版（v16）的 `features()` 里调用的是 `segment(gray, mask)` → 没写方法名 → 走的是
`segmentation.DEFAULT_METHOD = "C"`。所以 v16 的图里金色毛刺还是 C 的骨架，**没真正用 B20**，
GPT/用户指出得对。v17 改成显式 `segment(gray, mask, "B20")`。

## 改动（`demo/feature_extraction.py`）

- `features()`: `segment(gray, mask, "B20")`（加 TypeError 兜底：测试用 monkeypatch 的 segment 只收 2 个参数）
- `_skeleton_of()`: 同样 `segment(gray, mask, "B20")`
- 其它（v16 的 quality + 加权 FPS、去 X 偏置、多半径稳定性、BORDER_MARGIN=40、SIFT 描述子）不变

## 结果（`../v17_crossings_summary.csv`）

- 骨架像素：S08 C 62,706 → **B20 18,575**；S71 C 154,987 → **B20 18,295**（大幅减少毛刺）
- 20 对 × 2 图：**1398 点**（S46_2 只有 33 个，因为 B20 候选不够；其它 35 个）
- 构成：**X 交叉 164 + Y 分叉 1054 + 其它(端点) 180**
  （B20 骨架的分叉以 Y 型为主，几乎找不到 X；不是评分偏置）
- **1398/1398 在 skeleton 上、1398/1398 在 vessels 内**
- 离中心 <300px 的点：5–16 个/图，均值 10.5
- pytest 20 passed

## 配准结果（仍不可用）

20 对 `main.match`：15/20 能出 ≥4 对；successes 的 after_px 均值 **1724.8 px**；
5 对 Too few matches（S19,S21,S47,S50,S71）。
有好的：**S61 1.0 px (9对9内点)**、S49 18.3、S33 47.3、S24 49.7；也有崩的 S40 9636、S54 9048、S46 4330。

## 图

- `<pair>_crossings.jpg`：左=image_1，右=image_2，底图=② **B20** 着色（血管红/骨架黄）
- 青圈=X 交叉、绿圈=Y 分叉、品红圈=其它（端点）
- `<pair>_1_zoom.jpg` / `<pair>_2_zoom.jpg`：280×280 局部放大
- 生成脚本 `extras/make_v17_crossings.py`；汇总 `extras/summary_v17_crossings.py`
- 旧版：`../v16_crossings/`（其实是 C 骨架）、`../v15_crossings/` …
