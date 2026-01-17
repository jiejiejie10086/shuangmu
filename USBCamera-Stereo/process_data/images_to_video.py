import os
import cv2
import glob

# 配置参数（写在导入库下方，可由用户修改）
INPUT_PATH = r"result/3"  # 输入图片目录
OUTPUT_DIR = r"result"  # 输出视频目录
OUTPUT_FILENAME = r"merge"  # 输出视频文件名（不含扩展名）
OUTPUT_FORMAT = "avi"  # 输出视频格式（可选：mp4, avi, mov, mkv等）
FPS = 30  # 视频帧率（可自行调整）
QUALITY = 25  # 视频质量（0-100，100为最高质量）

# 视频格式与编码映射
# 支持的格式：mp4, avi, mov, mkv, webm
VIDEO_CODECS = {
    "mp4": cv2.VideoWriter_fourcc(*"mp4v"),  # MP4格式
    "avi": cv2.VideoWriter_fourcc(*"XVID"),  # AVI格式（高质量）
    "mov": cv2.VideoWriter_fourcc(*"mp4v"),  # MOV格式
    "mkv": cv2.VideoWriter_fourcc(*"mp4v"),  # MKV格式
    "webm": cv2.VideoWriter_fourcc(*"VP80")   # WebM格式
}

# 获取当前格式对应的编码
if OUTPUT_FORMAT.lower() in VIDEO_CODECS:
    VIDEO_CODEC = VIDEO_CODECS[OUTPUT_FORMAT.lower()]
else:
    print(f"警告: 不支持的视频格式 {OUTPUT_FORMAT}，将使用默认的MP4格式")
    VIDEO_CODEC = cv2.VideoWriter_fourcc(*"mp4v")
    OUTPUT_FORMAT = "mp4"

# 构建完整的输出路径
OUTPUT_PATH = os.path.join(OUTPUT_DIR, f"{OUTPUT_FILENAME}.{OUTPUT_FORMAT.lower()}")


def images_to_video(input_path, output_path, fps=30, codec=cv2.VideoWriter_fourcc(*"mp4v"), quality=100):
    """
    将图片按文件名顺序转换为视频
    
    Args:
        input_path: 输入图片目录
        output_path: 输出视频路径
        fps: 视频帧率
        codec: 视频编码
        quality: 视频质量（0-100）
    """
    # 检查输入路径是否存在
    if not os.path.isdir(input_path):
        print(f"错误: 输入路径 {input_path} 不存在")
        return False
    
    # 获取所有图片文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    image_files = []
    
    for ext in image_extensions:
        # 匹配小写扩展名
        image_files.extend(glob.glob(os.path.join(input_path, f"*{ext}")))
        # 匹配大写扩展名
        image_files.extend(glob.glob(os.path.join(input_path, f"*{ext.upper()}")))
    
    if not image_files:
        print(f"错误: 在 {input_path} 中没有找到图片文件")
        return False
    
    # 按文件名排序
    image_files.sort()
    
    # 读取第一张图片，获取视频尺寸
    first_image = cv2.imread(image_files[0])
    if first_image is None:
        print(f"错误: 无法读取第一张图片 {image_files[0]}")
        return False
    
    height, width, _ = first_image.shape
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 创建视频写入对象
    # 设置较高的比特率以确保高质量
    bitrate = int(width * height * fps * 0.1)  # 动态计算比特率
    writer = cv2.VideoWriter(
        output_path, 
        codec, 
        fps, 
        (width, height),
        isColor=True
    )
    
    if not writer.isOpened():
        print(f"错误: 无法创建视频写入对象 {output_path}")
        return False
    
    # 开始写入视频
    print(f"开始转换图片到视频，共 {len(image_files)} 张图片，帧率 {fps}fps")
    
    success_count = 0
    for i, image_path in enumerate(image_files):
        # 读取图片
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"警告: 无法读取图片 {image_path}，跳过")
            continue
        
        # 确保图片尺寸与视频尺寸一致
        if image.shape[0] != height or image.shape[1] != width:
            # 调整图片尺寸（如果不一致）
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)
        
        # 写入视频
        writer.write(image)
        success_count += 1
        
        # 显示进度
        if (i + 1) % 10 == 0 or (i + 1) == len(image_files):
            print(f"进度: {i + 1}/{len(image_files)} ({((i + 1) / len(image_files) * 100):.1f}%)")
    
    # 释放资源
    writer.release()
    
    print(f"\n转换完成: 成功写入 {success_count} 张图片到视频")
    print(f"输出视频: {output_path}")
    print(f"视频帧率: {fps}fps")
    print(f"视频尺寸: {width}x{height}")
    print(f"视频编码: {chr(codec & 0xFF)}{chr((codec >> 8) & 0xFF)}{chr((codec >> 16) & 0xFF)}{chr((codec >> 24) & 0xFF)}")
    
    return True


def main():
    """
    主函数
    """
    images_to_video(INPUT_PATH, OUTPUT_PATH, FPS, VIDEO_CODEC, QUALITY)


if __name__ == "__main__":
    main()
