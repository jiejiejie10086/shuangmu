import os
import cv2
import numpy as np
import time
import math
import torch
import re
from ultralytics import YOLO


# 相机纬度、经度和高度（用户可修改）
CPs = np.array([
    [28.22993993, 112.99483086, 36.764],  # （左）
    [28.22993927, 112.99482170, 36.788]   # （右）
])

# -----------------------------------可配置参数（用户可修改）----------------------------------------------#
# 输入输出配置
INPUT_VIDEO_PATH = r"data\binocular_video\1\output.mp4"  # 输入双目视频路径
OUTPUT_VIDEO_PATH = r"data\binocular_video\1\output_with_depth.mp4"  # 输出双目视频路径（左相机+深度图）

# 视频配置 - 3840×1080分辨率
VIDEO_WIDTH = 3840  # 视频宽度（左右拼接，左半部分为左相机，右半部分为右相机）
VIDEO_HEIGHT = 1080  # 视频高度
VIDEO_FPS = 30  # 输出视频帧率
VIDEO_CODEC = cv2.VideoWriter_fourcc(*"mp4v")  # 视频编码（mp4v为MP4格式）

# YOLO模型配置
YOLO_MODEL_PATH = r"runs\train\yolov11\weights\best.pt"  # YOLO模型路径
YOLO_CONF_THRESHOLD = 0.5  # 检测置信度阈值
YOLO_IOU_THRESHOLD = 0.45   # IOU阈值

# -----------------------------------双目相机的基本参数（直接从0.txt中提取）---------------------------------------#
print("使用直接提供的相机参数...")

# 左相机内参矩阵
left_camera_matrix = np.array([
    [1.80554143e+03, 0.00000000e+00, 9.07986803e+02],
    [0.00000000e+00, 5.34994575e+01, 2.62253899e+02],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
], dtype=np.float32)

# 左相机畸变系数
left_distortion = np.array([
    [-2.04328021e-02, 1.31622775e-03, -2.13122249e-01, -1.13617695e-01, 1.43737209e-04]
], dtype=np.float32)

# 右相机内参矩阵
right_camera_matrix = np.array([
    [1.29452162e+04, 0.00000000e+00, 1.14431294e+03],
    [0.00000000e+00, 9.06740569e+02, 2.95985617e+02],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
], dtype=np.float32)

# 右相机畸变系数
right_distortion = np.array([
    [-1.91602698, -0.2864878, -0.3994335, 0.39319993, 0.17906062]
], dtype=np.float32)

# 计算左右相机之间的平移向量
# 1度纬度≈111.32公里，1度经度在28度纬度处≈102.64公里
lat_diff = (CPs[1][0] - CPs[0][0]) * 111320.0  # 转换为米
lon_diff = (CPs[1][1] - CPs[0][1]) * 102640.0 * np.cos(np.radians(CPs[0][0]))  # 转换为米
alt_diff = CPs[1][2] - CPs[0][2]  # 高度差，单位米

# 构建平移向量（单位：mm）
T = np.array([lon_diff, lat_diff, alt_diff]) * 1000.0

# 使用单位旋转矩阵
R = np.eye(3, dtype=np.float32)

print("相机参数加载完成")

# 图像尺寸 (宽度, 高度) - 单个相机分辨率1920×1080
size = (1920, 1080)

# -----------------------------------SGBM配置（优化速度）---------------------------------------------------------#
# 优化SGBM参数，提高处理速度
blockSize = 1  # 降低blockSize，提高速度
numDisparities = 32  # 减少视差范围，提高速度
img_channels = 3

# 计算校正映射
R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(left_camera_matrix, left_distortion,
                                                              right_camera_matrix, right_distortion, size, R,
                                                              T)

# 校正查找映射表
left_map1, left_map2 = cv2.initUndistortRectifyMap(left_camera_matrix, left_distortion, R1, P1, size, cv2.CV_16SC2)
right_map1, right_map2 = cv2.initUndistortRectifyMap(right_camera_matrix, right_distortion, R2, P2, size, cv2.CV_16SC2)

# 创建SGBM对象（使用更快的模式）
stereo = cv2.StereoSGBM_create(
    minDisparity=1,
    numDisparities=numDisparities,
    blockSize=blockSize,
    P1=8 * img_channels * blockSize * blockSize,
    P2=32 * img_channels * blockSize * blockSize,
    disp12MaxDiff=-1,
    preFilterCap=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=100,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY  # 使用更快速的SGBM模式
)

# 可选：使用OpenCV CUDA加速（如果可用）
use_cuda = False
if cv2.cuda.getCudaEnabledDeviceCount() > 0:
    try:
        # 尝试使用CUDA加速的StereoBM
        stereo_cuda = cv2.cuda.StereoBM_create(numDisparities, blockSize)
        use_cuda = True
        print("使用CUDA加速的StereoBM")
    except Exception as e:
        print(f"CUDA加速不可用: {e}")
        use_cuda = False


def main():
    # 加载YOLO模型，确保使用GPU
    print(f"加载YOLO模型: {YOLO_MODEL_PATH}")
    # 强制使用GPU（0为GPU索引）
    model = YOLO(YOLO_MODEL_PATH)
    model.to('cuda:0' if torch.cuda.is_available() else 'cpu')
    # 检查YOLO使用的设备
    print(f"YOLO使用设备: {model.device}")
    print("YOLO模型加载完成")
    
    # 打开输入视频文件
    print(f"打开输入视频: {INPUT_VIDEO_PATH}")
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    
    if not cap.isOpened():
        print(f"无法打开输入视频: {INPUT_VIDEO_PATH}")
        return
    
    # 获取输入视频的帧率（可选，用于设置输出视频帧率）
    input_fps = cap.get(cv2.CAP_PROP_FPS)
    if input_fps > 0:
        print(f"输入视频帧率: {input_fps:.2f}fps")
    else:
        print(f"无法获取输入视频帧率，使用默认帧率: {VIDEO_FPS}fps")
    
    # 创建视频写入对象
    # 输出视频尺寸：左相机帧 + 深度图（拼接成1920×1080）
    output_width = VIDEO_WIDTH  # 左相机帧宽度（960） + 深度图宽度（960） = 1920
    output_height = VIDEO_HEIGHT  # 高度保持不变（1080）
    
    # 确保输出目录存在
    output_dir = os.path.dirname(OUTPUT_VIDEO_PATH)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 创建视频写入对象
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, VIDEO_CODEC, VIDEO_FPS, (output_width, output_height))
    
    if not out.isOpened():
        print(f"无法创建输出视频: {OUTPUT_VIDEO_PATH}")
        cap.release()
        return
    
    print(f"输出视频配置: 尺寸={output_width}×{output_height}, 帧率={VIDEO_FPS}fps")
    print("开始处理视频...")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            # 读取视频帧
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 切割为左右两张图片
            left_frame = frame[0:VIDEO_HEIGHT, 0:VIDEO_WIDTH//2]
            right_frame = frame[0:VIDEO_HEIGHT, VIDEO_WIDTH//2:VIDEO_WIDTH]
            
            # 降低处理分辨率，提高处理速度（可选）
            scale_factor = 0.5  # 缩放因子，可调整
            processed_width = int(left_frame.shape[1] * scale_factor)
            processed_height = int(left_frame.shape[0] * scale_factor)
            
            # 缩小图像进行处理
            left_frame_small = cv2.resize(left_frame, (processed_width, processed_height))
            right_frame_small = cv2.resize(right_frame, (processed_width, processed_height))
            
            # 重映射，校正畸变（注意：需要调整映射表尺寸以匹配缩小后的图像）
            # 由于映射表是基于原始分辨率创建的，我们需要先缩小映射表或直接缩小校正后的图像
            
            # 先对原始图像进行校正，然后缩小
            imgL_full = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
            imgR_full = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
            
            # 对原始尺寸图像进行畸变校正
            img1_rectified_full = cv2.remap(imgL_full, left_map1, left_map2, cv2.INTER_LINEAR)
            img2_rectified_full = cv2.remap(imgR_full, right_map1, right_map2, cv2.INTER_LINEAR)
            
            # 缩小校正后的图像，提高后续处理速度
            img1_rectified = cv2.resize(img1_rectified_full, (processed_width, processed_height))
            img2_rectified = cv2.resize(img2_rectified_full, (processed_width, processed_height))
            
            # 计算视差（使用CUDA加速如果可用）
            if use_cuda:
                # 使用CUDA加速的视差计算
                try:
                    # 将图像上传到GPU
                    gpu_imgL = cv2.cuda_GpuMat()
                    gpu_imgR = cv2.cuda_GpuMat()
                    gpu_imgL.upload(img1_rectified)
                    gpu_imgR.upload(img2_rectified)
                    
                    # 计算视差
                    gpu_disparity = stereo_cuda.compute(gpu_imgL, gpu_imgR)
                    
                    # 将结果下载到CPU
                    disparity = gpu_disparity.download()
                except Exception as e:
                    print(f"CUDA视差计算失败，使用CPU: {e}")
                    # 回退到CPU计算
                    disparity = stereo.compute(img1_rectified, img2_rectified)
            else:
                # 使用CPU计算视差
                disparity = stereo.compute(img1_rectified, img2_rectified)
            
            # 生成深度图（颜色图）
            dis_color = disparity.copy()
            dis_color = cv2.normalize(dis_color, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            dis_color = cv2.applyColorMap(dis_color, cv2.COLORMAP_JET)  # 使用JET颜色映射
            
            # 计算三维坐标数据值
            threeD = cv2.reprojectImageTo3D(disparity, Q, handleMissingValues=True)
            # 计算出的threeD，需要乘以16，才等于现实中的距离
            threeD = threeD * 16
            
            # 使用YOLO模型检测无人机（使用缩小后的图像提高速度）
            results = model(left_frame_small, conf=YOLO_CONF_THRESHOLD, iou=YOLO_IOU_THRESHOLD, verbose=False)
            
            # 在左相机帧上绘制检测结果
            annotated_left_frame = left_frame.copy()
            
            # 处理检测结果
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # 获取边界框坐标（基于缩小后的图像）
                    x1_small, y1_small, x2_small, y2_small = map(int, box.xyxy[0])
                    conf = box.conf[0]
                    cls = box.cls[0]
                    
                    # 只处理无人机类别（假设类别ID为0）
                    if cls == 0:
                        # 将边界框坐标缩放回原始大小
                        x1 = int(x1_small / scale_factor)
                        y1 = int(y1_small / scale_factor)
                        x2 = int(x2_small / scale_factor)
                        y2 = int(y2_small / scale_factor)
                        
                        # 计算目标中心点（原始大小）
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)
                        
                        # 计算目标中心点在缩小后的深度图中的位置
                        cx_small = int(cx * scale_factor)
                        cy_small = int(cy * scale_factor)
                        
                        # 获取目标中心点的三维坐标
                        if 0 <= cx_small < threeD.shape[1] and 0 <= cy_small < threeD.shape[0]:
                            x, y, z = threeD[cy_small, cx_small]
                            
                            # 计算距离原点（左相机）的距离
                            distance = math.sqrt(x**2 + y**2 + z**2) / 1000.0  # 转换为米
                            
                            # 绘制边界框（原始大小）
                            cv2.rectangle(annotated_left_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            # 显示距离信息
                            cv2.putText(annotated_left_frame, f"{distance:.2f}m", (x1, y1 - 10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            
            # 确保深度图尺寸与左相机帧一致
            if dis_color.shape != annotated_left_frame.shape:
                dis_color = cv2.resize(dis_color, (annotated_left_frame.shape[1], annotated_left_frame.shape[0]))
            
            # 拼接左相机帧和深度图，生成新的双目视频
            # 左半部分：带检测结果的左相机帧
            # 右半部分：深度图
            output_frame = cv2.hconcat([annotated_left_frame, dis_color])
            
            # 写入输出视频
            out.write(output_frame)
            
            # 显示处理进度
            if frame_count % 10 == 0:
                elapsed_time = time.time() - start_time
                fps = frame_count / elapsed_time
                print(f"处理进度: {frame_count}帧, 速度: {fps:.2f}fps")
            
    except Exception as e:
        print(f"处理过程中发生错误: {e}")
    finally:
        # 释放资源
        cap.release()
        out.release()
        
        # 计算处理时间和速度
        end_time = time.time()
        total_time = end_time - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print("\n视频处理完成！")
        print(f"总处理帧数: {frame_count}")
        print(f"总处理时间: {total_time:.2f}秒")
        print(f"平均处理速度: {avg_fps:.2f}fps")
        print(f"输出视频保存路径: {OUTPUT_VIDEO_PATH}")


if __name__ == "__main__":
    main()
