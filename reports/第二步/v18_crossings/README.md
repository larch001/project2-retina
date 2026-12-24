# v18 ③ 交叉点图（PR #5 最新预处理 + B20 骨架 + v16 评分）

## 这一版用了什么

- **① 预处理**：PR #5（`372f3c7`，PR 已 merged）默认 `preprocess_illumination_corrected(blend=0.55)`
  = 掩膜内高斯(σ60)背景校正（中位对准、clip ±72）+ CLAHE(2.0, 8×8) 与 `equalizeHist` 的 0.55/0.45 融合
- **② 分割**：`segment(gray, mask, "B20")`（feature_extraction 里显式指定）
- **③ 选点**：v16 的 quality（0.4 粗细 + 0.4 四半径稳定性 + 0.2 对比度，无 arms 偏置）+ 加权 FPS
- ④⑤ 不变

## 结果

- 20 对全量：**17 / 20 成功**，3 对 Too few matches（**S21, S28, S47**）
- after_px 均值 **550.18 px**（SSIM 0.6655）——仍不可用
- 逐对（成功）：S61 1.589、S08 2.177、S46 5.549、S53 13.654、S50 69.49、S33 70.397、
  S71 90.037、S24 91.457、S40 92.899、S65 170.964、S13 284.808、S19 834.788、
  S70 888.840、S69 970.567、S54 1548.155、S32 1761.204、S49 2456.567
- ③ 点：1398 个（S46_2 33 个）：X 163 + Y 1057 + 其它端点 178；
  **1398/1398 在 skeleton / vessels 上**；中心<300px 9–18 个/图，均值 11.9
- 存档：`results/history/20261224_1943_baseline_C.csv`；pytest 20 passed

## 图

- `<pair>_crossings.jpg`：左=image_1，右=image_2，底图=② 的 **B20** 着色（血管红/骨架黄）
- 青圈=X、绿圈=Y、品红圈=其它（端点）；`<pair>_1_zoom.jpg` / `_2_zoom.jpg` 放大
- 生成：`extras/make_v18_crossings.py`；汇总：`extras/summary_v18_crossings.py`
- 旧版：v17（旧预处理+B20）、v16（旧预处理+C）…
