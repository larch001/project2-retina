# Copilot instructions

本仓库的完整开发规范写在根目录的 **[AGENTS.md](../AGENTS.md)**，请先完整读一遍再动手。

最短版本：

1. 只改自己负责的那一个 `demo/*.py`，不动 `main.py`、`compare.py`、`tests/`、其他模块。
2. 不改函数签名，不改返回值的形状和类型。
3. 禁止 `torch` / `tensorflow` / `keras` / `onnxruntime` / `onnx`。
4. 禁止读取 `train/points/`（那是评分用的 GT，读它等于作弊）。
5. 读图用 `main.read_image`，不要用 `cv2.imread`（中文路径会失败）。
6. 改完必须跑 `uv run pytest`（要 5 passed）和 `uv run python compare.py baseline`（要 20/20，`after_px` 不能变差）。