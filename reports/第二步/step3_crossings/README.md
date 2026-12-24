# ③ 交叉点可视化（完全复用 ② 的分割着色）

每对图 3 张 jpg，直接打开看：

| 文件 | 内容 |
|---|---|
| `<pair>_crossings.jpg` | 左 = image_1、右 = image_2，底图=②的着色（血管红 / 骨架黄），交叉点用**蓝色圈 + 编号**标在骨架上 |
| `<pair>_1_zoom.jpg` | image_1 每个交叉点的 280×280 局部放大 |
| `<pair>_2_zoom.jpg` | image_2 每个交叉点的 280×280 局部放大 |

颜色含义：
- 青色圈 = **X 交叉**（4 条血管分支）
- 绿色圈 = **Y 分叉**（3 条血管分支）

## 验证结果（`../step3_crossings_summary.csv`）

- 20 对 × 2 图 = 40 图，每图 35 个点，共 **1400 个点**
- **1400 / 1400 全部在 ② 的 skeleton 骨架像素上**，也全部在 vessels 血管内
- 其中 **1326 个是 X 交叉点（4 臂），74 个是 Y 分叉点（3 臂）**
- 检测逻辑：`demo/feature_extraction.py` 的 `_junction_points`（度数≥3 的骨架像素聚簇 → 质心吸附到骨架像素 → 环上数分支 arms，只留 3 或 4）

生成脚本：`extras/make_step3_crossings.py`。