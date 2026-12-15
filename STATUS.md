# 项目进度板

> 这张表是"看别人在干什么"的第一入口。跑 `uv run python tools/status.py --write` 会自动刷新下面的 AUTO 区块；
> 人手维护的部分（目标 / 阻塞 / 本周重点）写在 AUTO 区块外面。

## 本周重点（手动填）

- 周目标：
- 当前最大风险：
- 需要谁支援：

## 状态（自动生成，勿手改）

<!-- AUTO:STATUS -->
### 模块

| 模块 | 负责人 | 文件 | 行数 | 改动 | TODO | 最近提交 |
|---|---|---|---|---|---|---|
| ① 预处理 | 杨逸轩 | `demo/preprocessing.py` | 10 | 28h | 0 | b14fbc1 chore: 初始化协作骨架（uv + 五模块 + 评测 + 文档） |
| ② 血管分割 | 郭麟阁 | `demo/segmentation.py` | 25 | 29h | 0 | b14fbc1 chore: 初始化协作骨架（uv + 五模块 + 评测 + 文档） |
| ③ 特征点 | 腊炽 | `demo/feature_extraction.py` | 15 | 9h | 0 | b14fbc1 chore: 初始化协作骨架（uv + 五模块 + 评测 + 文档） |
| ④ 匹配 | 汤亦成 | `demo/matching.py` | 14 | 28h | 0 | b14fbc1 chore: 初始化协作骨架（uv + 五模块 + 评测 + 文档） |
| ⑤ 配准 | 朱晨露 | `demo/registration.py` | 12 | 28h | 0 | b14fbc1 chore: 初始化协作骨架（uv + 五模块 + 评测 + 文档） |

### 最新自测

| 路线 | 成功/总数 | 配准前(px) | 配准后(px) | SSIM | 文件 |
|---|---|---|---|---|---|
| baseline | 20/20 | 56.32 | **5.01** | 0.8695 | `results/baseline.csv` |
| reference | 20/20 | 56.32 | **5.01** | 0.8695 | `results/reference.csv` |
| vessels | 20/20 | 56.32 | **5.11** | 0.8696 | `results/vessels.csv` |

_更新时间：2026-12-15 19:35_
<!-- /AUTO:STATUS -->

## 完成定义（DoD）

一个模块算"完成"，必须同时满足：

1. `uv run pytest` 全绿；
2. `uv run python compare.py baseline`（或 `vessels`）跑满 20 对，`after_px` 不劣于 `results/reference.csv`；
3. `uv run python tools/save_result.py <mode> --by <你的代号>` 存过一次历史成绩；
4. PR 描述里贴了：改了什么、指标变化、一张图、一个失败案例。

## 阻塞记录

| 日期 | 谁 | 卡在哪 | 状态 |
|---|---|---|---|
|  |  |  |  |