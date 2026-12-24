# Project 2｜眼底图像特征提取与配准

同一只眼睛先后拍两张眼底照片，找出两张图之间的对应点，估计变换矩阵，把第二张对齐到第一张上。
课程 Project 2（5 人组）。

## 这个文件夹现在只剩这些

```
具体工作文件夹/
├── demo/                  ← 提交物（按助教要求：6 个 .py + README；images/points/registred_images 空目录）
├── train/                 ← 课程数据（40 张图 + 20 个点的真值文件，评测用，不提交）
├── reports/第二步/         ← ③ 特征点的结果图（20 对 + 放大图 + summary.csv + README）
├── compare.py             ← 20 对评测（after_px / SSIM）
├── results/baseline.csv   ← 最近一次评测结果
├── pyproject.toml / uv.lock / requirements.txt  ← 环境
└── README.md
```

**提交只交 `demo/` 文件夹**（压缩成 zip 上传），里面每个 `.py` 的接口不能改。
运行一次会产生 `demo/points/control_points_*.txt` 和 `demo/registred_images/*`。

## 怎么跑

```powershell
# 在 具体工作文件夹/ 下
uv sync
# 把要测的一对图放到 demo/images/：<编号>_1.jpg、<编号>_2.jpg
uv run python demo/main.py demo
# 20 对全部评测（读 train/ → results/baseline.csv）
uv run python compare.py baseline
```

依赖：Python 3.13、numpy、opencv-python（SIFT/USAC_MAGSAC）、scikit-image（评测做 SSIM）。
读图用 `demo/main.py` 里的 `read_image`（中文路径要用 `cv2.imdecode`，不能直接用 imread）。

## 当前状态（2026-12-24）

- 已合并 **PR #5**：① 预处理现在默认 `preprocess_illumination_corrected(blend=0.55)`
  （掩膜内高斯 σ60 背景校正 + CLAHE，再与 `equalizeHist` 55/45 融合）。
- ② 分割：③ 内显式调用 **B20**（更干净、毛刺少的骨架）。
- ③ 特征点：只从 B20 骨架上挑 15–35 个点（交叉点里取 X/Y 分叉，加最多 5 个较粗端点），
  按「粗细 + 多半径稳定性 + 对比度」打分，带质量权重的最远点采样铺开全图。
- **最近一次 20 对评测：17/20 成功，平均 after_px = 550.18 px，SSIM = 0.6655**（S21、S28、S47 Too few matches）。
  这个结果还不可用。历史最好成绩是旧预处理 + C 骨架 + v8 特征（SIFT 6000 + 分叉点）的 **1.8403 px**，
  20/20；那套代码在 git 历史里，不在当前 ③。
- ③ 的点都落在 B20 的 skeleton 上（1400/1400）；但在两图间可重复率低，④ 匹配不上。
  下一步建议：③ 回退到 v8 的 6000 个 SIFT 点 + 分叉点（最新预处理 + B20 下实测 20/20、2.1787 px）。

## 结果图在哪

`reports/第二步/`：20 张 `<pair>_crossings.jpg`（左=image_1、右=image_2，底图是 B20 的着色：
血管红/骨架黄，青圈=X交叉、绿圈=Y分叉、品红圈=端点），`zoom/` 有每对的 280×280 放大图，
`summary.csv` 是每对点数统计。

## 历史

清理前的完整实验记录、文档、脚本（v0–v18、多版图）在 git 历史 commit `3d067be` 及以前：
`git show 3d067be:docs/实验记录.md`，或 `git checkout 3d067be -- <路径>` 可以找回。
