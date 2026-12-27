# Project 2 提交包

这个文件夹**只用于提交**。内容：

```
提交_Project2/
└── demo/                  ← 要提交的文件夹（助教要求的结构）
    ├── main.py
    ├── preprocessing.py  ①
    ├── segmentation.py   ②
    ├── feature_extraction.py ③
    ├── matching.py       ④
    ├── registration.py   ⑤
    ├── README.md         运行说明（环境、依赖、命令、输出格式）
    ├── requirements.txt  Python 依赖（pip install -r requirements.txt）
    └── images/ points/ registred_images/   空目录，测试时放输入/产生输出
```

打包时把 `demo/` 文件夹（含 6 个 `.py` + `README.md` + `requirements.txt`）压缩即可；`train/`、`reports/` 等都不提交。

当前处理流程：① PR #5 光照校正预处理 → ② B20 分割 → ③ B20 骨架全部交叉点（自适应去重 + 18px 密集串合并，无端点；每图 125–265 个，平均 189.7）→ ④ C 版原图精修/双向复核/补点 → ⑤ MAGSAC++ 全局单应 + 微分同胚 Demons 局部校正。
20 对训练集自测（2026-12-27，非最终成绩）：compare.py baseline 20/20，after_px（仅全局 H）2.0905 px，SSIM 0.88647，平均内点 259.8；按完整位移场点映射平均误差 1.5510 px（15 对改善 / 5 对上升）。
