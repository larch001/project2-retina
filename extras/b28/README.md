# B28 骨架末梢剪枝实验

以主分支 63f4c84 的 B20 和 V23 为基准。独立运行，不改主流程。建议默认保留未剪枝骨架。

## 使用

在仓库根目录运行合成骨架检查，可指定图像核对五档 V23 选点数。

```bash
uv run python extras/b28/check.py
uv run python extras/b28/check.py train/images/S19_1.jpg
```

S19_1 的参考输出依次为 265、245、220、185、169。批量评估时复用一份预处理结果和 B20 掩膜。在仓库根目录可用下列方式接入，image 为原始 BGR 图像。

```python
import sys
sys.path.insert(0, "demo")
from preprocessing import preprocess
from feature_extraction import features_with_skeleton
from extras.b28.spurs import segment_pruned

gray, mask = preprocess(image)
vessels, skeleton = segment_pruned(gray, mask, limit=12)
xy, desc = features_with_skeleton(gray, mask, image.shape, skeleton, vessels)
```

已有 B20 骨架时，prune(skeleton, limit) 直接返回布尔数组。from_mask(vessels, limit) 先做 Zhang 细化再剪枝，返回 0/255 uint8。limit=0 关闭剪枝。显式把骨架传入 V23 可避免重新分割。

## 方法

1200×1200 坐标系，正交边长 1，对角边长 √2。有正交绕角路径时排除对角捷径。沿每个端点走到第一个度数至少为 3 的节点，只剪路径长度不超过阈值的末梢。保留交点本身和交点间短边，单个节点至少留两臂，孤立的两端线段不剪。单轮决策，不迭代。掩膜保持不变。

## 20 对结果

同一预处理和未改动的 V23 特征提取、匹配、单应配准。每对以控制点映射后的原图欧氏距离均值评分，再对 20 对等权汇总。控制点仅用于评分。五组全部成功。

|剪枝阈值 px|平均误差 px|中位数 px|改善对数|每图特征点|每对内点|
|---|---:|---:|---:|---:|---:|
|未剪枝|2.49184|1.98784|—|189.70|49.20|
|4|2.51240|2.21784|10|183.95|48.80|
|8|2.74223|2.10025|9|164.68|46.00|
|12|3.02831|1.87887|12|146.35|43.70|
|16|2.50319|1.92223|11|136.88|40.95|

12 px 改善 12 对，但 S71 内点从 23 降到 12，误差从 7.35 升到 19.73 px。没有一档降低全组平均误差。详见 [逐对结果](pairs.csv) 和 [汇总](summary.csv)。feature_seconds 仅计特征提取。多半径补充点不等于人工标注。

下图左半为 B20，右半为 12 px。青线为保留骨架，橙色为剪去的末梢，黄、粉、绿圈分别标记三臂、四臂和多半径补充候选。

![S71 和 S70 剪枝前后对照](sample.png)
