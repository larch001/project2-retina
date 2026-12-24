# 助教 GT 控制点图（画在 B20 分割的着色图上）

每个 `<编号>_gt.jpg`：**左 = image_1（fixed），右 = image_2（moving）**。
底图 = 最新预处理 + **B20 分割**的着色：**红 = 血管，黄 = 骨架**。
白圈加品红边点 = 助教 `train/points/control_points_<编号>.txt` 的 **10 对 GT 控制点**；
**左右同号码 = 同一对真值点**（第 i 行：x_fixed y_fixed | x_moving y_moving）。

坐标换算：原图 2912 → 工作坐标 1200 用 `x1200 = (x + 0.5) × 1200/2912 − 0.5`（和 ③ 的坐标换算一致）。
GT 文件没改；这幅图只是把坐标画出来。

## 数据（`gt_points.csv`）

共 400 个点（20 对 × 2 图 × 10 点，原图坐标系）：

- 正好落在 **skeleton 像素上**：76 / 400（19%）
- 落在 **vessel 血管掩膜内**：328 / 400（82%）
- 到最近 skeleton 的距离：中位 **1.0 px**，≤2px 285 个，≤5px 384 个，≤10px 398 个，最大 31.4
- 到最近 vessel 的距离：中位 **0.0 px**，≤2px 377 个，≤5px 398 个，最大 30.6

→ 助教的 GT 点绝大多数在血管上（有的离骨架 1–2 px，因为手点通常点在血管中心但不一定正好落在单像素骨架上）。
`gt_points.csv` 列：pair, point_id, image_no, x_original, y_original, x_1200, y_1200,
dist_to_skeleton_px, dist_to_vessel_px, on_skeleton, on_vessel。

生成脚本：`extras/make_gt_points_report.py`（读 `train/points` 只用于画图，不进入任何算法）。

## 规律分析

`规律分析.md` + `gt_patterns.csv`（每点的 d_skel / skel_deg / arms8_at_nn / d_feature / dt_at_nn）：
GT 多在血管中心线附近（到骨架中位 1.4px），但只有 59/400（14.8%）正好在 degree≥3 的分叉像素上；
84% 最近骨架像素是普通血管段；不过 63.8% 的 GT 在 8px 环内有 ≥3 条分支。
85% 的 GT 离我们 v23 交叉点 ≤20px（中位 5.4px）；外围 r≥300 占 71%；血管粗细中位 4px。
