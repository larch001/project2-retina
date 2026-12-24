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
    └── images/ points/ registred_images/   空目录，测试时放输入/产生输出
```

打包时把 `demo/` 文件夹（含 6 个 `.py` + `README.md`）压缩即可；`train/`、`reports/` 等都不提交。

当前处理流程：① PR #5 光照校正预处理 → ② B20 分割 → ③ B20 骨架全部交叉点 + 端点（大小分支末端）
（每图 341–869 个，平均 531.6）→ ④ 匹配 → ⑤ USAC_MAGSAC 单应。
20 对训练集自测：20/20 成功，after_px 2.6163 px，SSIM 0.87877。
