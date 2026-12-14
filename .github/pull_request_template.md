## 这个 PR 做了什么

<!-- 一句话，例：把预处理从直方图均衡换成 CLAHE，S08 的 after_px 从 2.01 降到 1.62 -->

## 涉及模块

- [ ] ① preprocessing
- [ ] ② segmentation
- [ ] ③ feature_extraction
- [ ] ④ matching
- [ ] ⑤ registration
- [ ] 共享文件（main.py / compare.py / 配置 / 文档）

## 自测结果

| 路线 | 成功/总数 | before_px | after_px | SSIM |
|---|---|---|---|---|
| baseline 改前 |  |  |  |  |
| baseline 改后 |  |  |  |  |

- `uv run pytest`：通过 / 失败
- 存档文件名（`results/history/...`）：

## 图和失败案例

<!-- 贴一张效果图；并写明哪一对变差了、为什么 -->

## 检查清单

- [ ] 只改了自己负责的文件（共享文件改动已在描述里说明）
- [ ] 没有提交 `train/images`、`demo/images`、`.venv`、`__pycache__`
- [ ] 函数名 / 参数 / 返回格式没变（变了就是破坏契约，需要先讨论）