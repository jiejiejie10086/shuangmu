import os
import cv2
import glob

# 输入输出路径配置（写在加载库下方，可由用户指定）
LEFT_INPUT_PATH = r"result/2"    # 左相机图片目录
RIGHT_INPUT_PATH = r"result/1"  # 右相机图片目录
OUTPUT_PATH = r"result/3"  # 拼接后图片输出目录

def stitch_images(left_path, right_path, output_path):
    """
    将左右两张图片拼接成一张，左右并排，不丢失分辨率
    
    Args:
        left_path: 左图片路径
        right_path: 右图片路径
        output_path: 拼接后图片输出路径
    """
    # 读取左右图片
    left_img = cv2.imread(left_path)
    right_img = cv2.imread(right_path)
    
    if left_img is None:
        print(f"错误: 无法读取左图片 {left_path}")
        return False
    
    if right_img is None:
        print(f"错误: 无法读取右图片 {right_path}")
        return False
    
    # 获取图片尺寸
    left_height, left_width = left_img.shape[:2]
    right_height, right_width = right_img.shape[:2]
    
    # 确保左右图片高度相同（如果不同，使用最大高度，填充黑色）
    max_height = max(left_height, right_height)
    
    # 调整左图片高度（如果需要）
    if left_height < max_height:
        left_padded = cv2.copyMakeBorder(left_img, 0, max_height - left_height, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    else:
        left_padded = left_img
    
    # 调整右图片高度（如果需要）
    if right_height < max_height:
        right_padded = cv2.copyMakeBorder(right_img, 0, max_height - right_height, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    else:
        right_padded = right_img
    
    # 拼接图片（左右并排）
    stitched_img = cv2.hconcat([left_padded, right_padded])
    
    # 保存拼接后的图片
    cv2.imwrite(output_path, stitched_img)
    
    return True


def main():
    """
    主函数：处理所有图片的拼接
    """
    # 创建输出目录（如果不存在）
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)
    
    # 获取左右目录下的所有图片文件
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    
    # 获取左目录下的所有图片
    left_images = []
    for ext in image_extensions:
        left_images.extend(glob.glob(os.path.join(LEFT_INPUT_PATH, ext)))
        left_images.extend(glob.glob(os.path.join(LEFT_INPUT_PATH, ext.upper())))
    
    # 获取右目录下的所有图片
    right_images = []
    for ext in image_extensions:
        right_images.extend(glob.glob(os.path.join(RIGHT_INPUT_PATH, ext)))
        right_images.extend(glob.glob(os.path.join(RIGHT_INPUT_PATH, ext.upper())))
    
    # 按文件名排序
    left_images.sort()
    right_images.sort()
    
    # 创建左右图片的字典，键为文件名（不含扩展名），值为文件路径
    left_dict = {os.path.splitext(os.path.basename(img))[0]: img for img in left_images}
    right_dict = {os.path.splitext(os.path.basename(img))[0]: img for img in right_images}
    
    # 找出共同的文件名（左右都有的图片）
    common_filenames = sorted(set(left_dict.keys()) & set(right_dict.keys()))
    
    if not common_filenames:
        print("错误: 没有找到左右都有的图片文件")
        return
    
    # 开始拼接图片
    print(f"开始拼接图片，共找到 {len(common_filenames)} 对匹配的图片")
    
    success_count = 0
    for filename in common_filenames:
        left_img_path = left_dict[filename]
        right_img_path = right_dict[filename]
        
        # 获取图片扩展名
        _, ext = os.path.splitext(left_img_path)
        
        # 创建输出图片路径
        output_img_path = os.path.join(OUTPUT_PATH, f"{filename}_stitched{ext}")
        
        # 拼接图片
        if stitch_images(left_img_path, right_img_path, output_img_path):
            print(f"成功拼接: {filename}")
            success_count += 1
        else:
            print(f"拼接失败: {filename}")
    
    print(f"\n拼接完成: 成功 {success_count} 张，失败 {len(common_filenames) - success_count} 张")
    print(f"拼接后的图片保存在: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
