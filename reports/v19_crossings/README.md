# ③ 特征点结果图（最新 v19：最新预处理 + B20 骨架，全部交叉点）

`<编号>_crossings.jpg`：**左 = image_1（fixed），右 = image_2（moving）**，底图是 ② 的 B20 着色：
**红 = 血管，黄 = 骨架**。
- **青色圈** = X 型交叉点（4 条分支）
- **绿色圈** = Y 型分叉点（3 条分支）
- **品红圈** = 其它特殊点（较粗的骨架端点）
- 这版**没有**给每个圈标编号（点太多，号码会糊）；`zoom/<编号>_1_top12.jpg`、`zoom/<编号>_2_top12.jpg` 是每张图质量最高的前 12 个点的 280×280 局部放大（标题 `#序号 arms=`）。
- 两张图的点是各自独立检测的（③ 不配对）；对应是 ④ 匹配的任务。

## 数字（`summary.csv`）

- 40 张图共 **6816 点**：每图 101–324 个，平均 **170.4**
- X 交叉 1223 + Y 分叉 4691 + 其它端点 902；**6816/6816 在 skeleton 上，也在 vessels 内**
- 离中心 <300px 的点：23–96 个/图，平均 64.1（不再只有 35 个名额）
- 评测：`results/baseline.csv`（v19）→ **20/20 成功，after_px 3.4472 px，SSIM 0.87485**，平均内点 37.3
- 设置：`preprocess_illumination_corrected(blend=0.55)`（PR #5）+ `segment(..., "B20")` +
  `_junction_points` 的全部交叉点 + `_other_candidates` 的全部较粗端点；quality = 粗细+多半径稳定性+对比度；
  SIFT 128 维描述子

旧版本（v18 及以前）的图在 `../v18_crossings` 等目录保留作过程记录。
生成脚本：`extras/make_v19_crossings.py`；汇总脚本：`extras/summary_v19_crossings.py`。
