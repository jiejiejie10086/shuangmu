# 立体视觉目标检测与定位系统

## 项目概述
本项目实现了基于YOLOv11的立体视觉目标检测与定位系统，包括相机标定、模型训练、目标检测、深度估计和3D定位等功能。

## 目录结构
```
.
├── model/                  # 模型文件目录
│   └── best.pt            # 训练好的YOLOv11模型
├── process_data/           # 数据处理目录
│   ├── json/              # 标定结果和RTK数据
│   └── rtk/               # RTK数据处理脚本
├── Script_CamParaEst_json.py  # 相机标定脚本
├── sgbm-video.py            # 立体视觉深度估计（视频）
├── stereo_camera_interface.py # 立体相机接口
├── stereo_image_stitcher.py   # 立体图像拼接
├── test.py                  # 模型测试脚本
├── test_my.py               # 自定义测试脚本
├── train_custom.py          # 自定义训练脚本
├── train_my.py              # 主要训练脚本
├── yolo11n.pt               # YOLOv11预训练模型
└── yolo_depth_estimation.py # YOLO深度估计
```

## 环境配置
1. 安装Python 3.8+
2. 安装依赖包：
   ```bash
   pip install opencv-python numpy torch ultralytics pillow matplotlib
   ```

## 功能说明

### 1. 相机标定
使用`Script_CamParaEst_json.py`进行相机标定，生成内参和外参：
```bash
python Script_CamParaEst_json.py
```
- 输入：`rtk_and_pix.json`（RTK数据和像素坐标）
- 输出：`calibration_results.json`（标定结果）

### 2. 模型训练
使用`train_my.py`训练YOLOv11模型：
```bash
python train_my.py
```
- 加载预训练模型`yolo11n.pt`
- 训练100个epoch
- 支持GPU加速
- 训练结果保存在`runs/my_train/`目录

### 3. 目标检测
使用`test.py`进行目标检测，支持单张图像、文件夹和视频：
```bash
python test.py
```
- 加载训练好的模型`best.pt`
- 交互式选择测试类型
- 支持置信度和IOU阈值调整
- 结果保存在`test_results/`目录

### 4. 深度估计与定位
- `sgbm-video.py`：使用SGBM算法进行视频深度估计
- `yolo_depth_estimation.py`：结合YOLO检测和深度估计
- `stereo_camera_interface.py`：立体相机实时接口

### 5. 数据处理
- `process_data/rtk/`：RTK数据处理和滤波
- `images_to_video.py`：图像序列转视频
- `rename_images.py`：图像重命名工具

## 使用流程
1. 采集立体图像和RTK数据
2. 运行相机标定脚本生成内参和外参
3. 准备训练数据集
4. 运行训练脚本训练模型
5. 使用测试脚本进行目标检测
6. 结合深度估计进行3D定位

## 主要技术栈
- YOLOv11：目标检测
- OpenCV：图像处理和相机标定
- PyTorch：深度学习框架
- SGBM：立体匹配算法
- RTK：高精度定位

## 注意事项
1. 确保相机标定数据准确，否则会影响定位精度
2. 训练模型时建议使用GPU加速
3. 深度估计精度受图像质量和基线长度影响
4. 实时处理时注意性能优化

## 示例命令
```bash
# 相机标定
python Script_CamParaEst_json.py

# 模型训练
python train_my.py

# 模型测试
python test.py

# 视频深度估计
python sgbm-video.py
```