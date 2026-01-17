import os
import glob

# 输入路径配置（写在最开头）
INPUT_PATH = r"result/1"  # 替换为你的图片目录路径


def rename_images(input_path):
    """
    将输入路径中的所有图片从00000开始重命名
    
    Args:
        input_path: 包含图片的目录路径
    """
    # 检查输入路径是否存在
    if not os.path.isdir(input_path):
        print(f"错误: {input_path} 不是一个有效的目录")
        return False
    
    # 定义支持的图片扩展名（包括大小写）
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp', '*.tiff', '*.webp']
    
    # 获取所有图片文件
    image_files = []
    for ext in image_extensions:
        # 匹配小写扩展名
        image_files.extend(glob.glob(os.path.join(input_path, ext)))
        # 匹配大写扩展名
        image_files.extend(glob.glob(os.path.join(input_path, ext.upper())))
    
    # 去重（避免同一文件被多次匹配）
    image_files = list(set(image_files))
    
    # 按文件名排序
    image_files.sort()
    
    # 如果没有找到图片文件
    if not image_files:
        print(f"在 {input_path} 中没有找到图片文件")
        return False
    
    # 开始重命名
    renamed_count = 0
    for i, old_path in enumerate(image_files):
        # 提取文件扩展名
        _, ext = os.path.splitext(old_path)
        ext = ext.lower()  # 转换为小写以保持一致性
        
        # 创建新文件名（5位数字格式）
        new_filename = f"{i:05d}{ext}"
        new_path = os.path.join(input_path, new_filename)
        
        # 重命名文件（直接覆盖原文件）
        os.rename(old_path, new_path)
        print(f"已重命名: {os.path.basename(old_path)} -> {new_filename}")
        renamed_count += 1
    
    print(f"\n重命名完成，共重命名 {renamed_count} 个图片文件")
    return True


if __name__ == "__main__":
    # 直接调用重命名函数，使用配置的输入路径
    rename_images(INPUT_PATH)
