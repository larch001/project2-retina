# 各版本点图（直接打开 jpg 看）

每个版本一个文件夹，里面是 **20 对**的点图，文件名就是配对编号（`S08.jpg` … `S71.jpg`）。
图上：**绿色 = SIFT keypoints，红色 = 血管分叉点**；标题里写了点数
（`SIFT x + bifur y = 总数`）和版本配置。

| 文件夹 | 版本 | 配置 | after_px |
|---|---|---|---|
| `v6_SIFT4000_dedup10/` | v6 | SIFT 4000 + 分叉点去重 10 | 1.8938 |
| `v7_SIFT6000_dedup6/` | v7 | SIFT 6000 + 分叉点去重 6 | 1.8592 |
| `v8_SIFT6000_dedup6_merge4/` | v8（当前） | SIFT 6000 + 去重 6 + 与 SIFT 点去重合并（<4px） | **1.8403** |

## 看对比

- 同一对图看三个版本：`v6.../S71.jpg` → `v7.../S71.jpg` → `v8.../S71.jpg`
- 点数变化最大的可以看 `S54`、`S49`、`S69`、`S71`、`S08`

## 三种尝试的每一代点图

`../attempts_points/<尝试>/<代>_<配对>.jpg`，例如
`../attempts_points/A_nfeatures/A_gen2_S54.jpg`；
也有合并图 `../attempts_points/A_nfeatures_grid.jpg`（行 = 代，列 = S08 / S54 / S71）。

## 说明

- v0–v5 当时没有留点图，只有 `docs/实验记录.md` 里的数字；
  从 v6 开始每个版本都有 20 对点图。
- 没有 HTML 汇总页，直接打开上面这些普通图片文件即可。
