# Project 2 · 眼底配准 C 版

在 VS Code 或 Jupyter 中打开本目录的 `your_code.ipynb`，选择 Python 内核，执行全部单元。使用独立的演示目录，预测只读取 `images/`。不要把训练集标注放在输出目录。重新运行会覆盖同名预测。

## 环境

在 Python 3.12 下安装以下依赖。VS Code 还需 Python 与 Jupyter 扩展。

```sh
python -m pip install numpy==2.5.5 opencv-python==5.1.0.95 scipy==1.18.1 scikit-image==0.26.0 ipykernel==7.4.0
```

## 输入与输出

每对图像的前缀相同。固定图放在 `images/S08_1.jpg`，移动图放在 `images/S08_2.png`。也支持两张均为 JPG。前缀可以改变，输入需为 2912×2912，按三通道彩色图解码。不要同时提供同一前缀的多个移动图。

- `points/control_points_S08.txt` 为无表头四列，依次为固定图 x、y 和移动图 x、y。单位为原图像素，最多 20 对，保留三位小数。
- `registred_images/S08_2.png` 为配准后的彩色图。目录拼写按课程要求，文件名和扩展名与移动图相同。

程序先用绿色血管特征完成粗匹配，再到原图校准、检查并增补观测。MAGSAC++ 估计全局单应矩阵，局部位移场修正剩余偏差。所有输出坐标来自观测。无需额外模型、训练数据、外部脚本或网络服务。
