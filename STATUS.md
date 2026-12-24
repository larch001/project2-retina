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
| ① 预处理 | 杨逸轩 | `demo/preprocessing.py` | 41 | 2d | 0 | 95a87f5 feat(preprocess): guard field-o... |
| ② 血管分割 | 郭麟阁 | `demo/segmentation.py` | 108 | 4h | 0 | 82d0f43 fix(B/C): reuse FOV skeleton, e... |
| ③ 特征点 | 腊炽 | `demo/feature_extraction.py` | 78 | 4h | 0 | 1707ea3 fix(features): restore skeleton... |
| ④ 匹配 | 汤亦成 | `demo/matching.py` | 146 | 4h | 0 | fb2619f feat(matching): refine candidat... |
| ⑤ 配准 | 朱晨露 | `demo/registration.py` | 38 | 0h | 0 | a5be913 refactor(registration): keep va... |

### 最新自测

| 路线 | 成功/总数 | 配准前(px) | 配准后(px) | SSIM | 文件 |
|---|---|---|---|---|---|
| baseline | 20/20 | 56.32 | **1.89** | 0.8795 | `results/baseline.csv` |
| reference | 20/20 | 56.32 | **5.01** | 0.8695 | `results/reference.csv` |
| vessels | 20/20 | 56.32 | **1.89** | 0.8793 | `results/vessels.csv` |

_更新时间：2026-12-21 23:05_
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