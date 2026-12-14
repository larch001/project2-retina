# Project 2｜眼底配准小组开发包

在解压后的根目录运行。建议使用英文路径。train 包含课程提供的 20 对图像及人工点，仅用于开发。五人自由认领模块，每次先只改自己的文件，保留函数名、参数与输出格式。

    python -m pip install -r requirements.txt
    python compare.py baseline
    python compare.py vessels

结果写到 results 下同名 CSV，每次覆盖。reference.csv 保留初始成绩。比较前请另存上轮结果。默认路线跳过模块②，优化②时运行 vessels。两条路线均可独立运行。

## 模块认领表

|认领人|demo 文件及接口|优化任务与建议记录|
|---|---|---|
|待选|preprocessing.py · preprocess(image)|BGR 转 1200×1200 灰度图和 uint8 视场掩膜。比较均衡化、滤波和边缘遮罩。|
|待选|segmentation.py · segment(gray, mask)|返回同尺寸二值血管和骨架。比较黑帽核尺度、Otsu、去毛刺，保留 skeletonize 供拓展复用。|
|待选|feature_extraction.py · features(gray, mask, original_shape)|返回原图坐标 N×2 和单位长度浮点描述子 N×D。比较角点、分叉点和窗口大小。|
|待选|matching.py · match(x,d,y,e)|返回两组等长 M×2 对应点，先固定后移动。比较 NCC 阈值和双向验证，记录剩余点数。|
|待选|registration.py · register(a,b,x,y)|返回配准图、内点 K×4、移动到固定的 3×3 矩阵。比较仿射和投影模型，记录误差与失败率。|

每人提交修改文件、参数、对照表及一个失败案例。换算回原始像素坐标，统一 (x,y)。每对用 10 个人工点评价变换后欧氏距离，SSIM 用绿色通道全图缩至 512 方形计算。人工点不参与拟合。指标是本地代理，正式口径以助教为准。

## 正式定量测试

只交 demo 内的 6 个 Python 文件及运行说明。安装 numpy 和 opencv-python，将输入放到 demo/images，从项目根目录运行 python demo/main.py demo 。可选 --vessels。输出到 demo/points 和 demo/registred_images。不要提交训练图、模型或标注。测试仅用传统算法或简单机器学习，禁止外部数据和深度模型。

## 软件联调与人工检查

OpenCV 负责自动处理，SimpleITK 输出单层 NIfTI。ITK-SNAP 和 3D Slicer 任选或分别启动，需要单独安装并替换路径。手工检查不进入评分。导出会覆盖同名文件，人工修改请另存。

    python -m pip install SimpleITK
    python extras/review.py train/images/S08_1.jpg
    python extras/review.py train/images/S08_1.jpg --itksnap "安装路径/ITK-SNAP.exe"
    python extras/review.py train/images/S08_1.jpg --slicer "安装路径/Slicer.exe"

## 仅用于报告和展示的深度学习拓展

    python -m pip install onnxruntime
    python compare.py deep --model vessel.onnx

需自行准备兼容的血管分割模型，包内无权重。extras/deep.py 要求单输入 float32 NCHW [1,1,H,W]，均衡化绿色通道除以255，首输出为同布局血管概率。模型预处理不同需修改适配器。固定阈值 0.5，随后与传统分割共用骨架、角点、匹配及配准。比较 vessels.csv 与 deep.csv，baseline.csv 作为无分割对照。报告注明模型来源、训练数据、失败数和运行环境。20 对数据含重复照片，若训练模型须按照片分组隔离训练和验证，不能把训练结果当泛化成绩。
