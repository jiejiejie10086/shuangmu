# from ultralytics import YOLO
# import os
# import torch
# import shutil
import os
import sys

# 添加项目路径到Python路径
project_root = r'E:\PHD\anti_uav\project\AntiUAV_Improved_Based_on-YOLOv11-main'
sys.path.insert(0, project_root)

# 添加 ultralytics-main 到路径
ultralytics_path = os.path.join(project_root, 'ultralytics-main')
sys.path.insert(0, ultralytics_path)

# 现在导入 ultralytics
try:
    from ultralytics import YOLO
    print("成功导入 ultralytics")
except ImportError as e:
    print(f"导入失败: {e}")
    sys.exit(1)

import torch
import shutil

def main():
    # 检查CUDA是否可用
    if torch.cuda.is_available():
        print(f"CUDA可用! 发现{torch.cuda.device_count()}个GPU设备")
        print(f"当前GPU: {torch.cuda.get_device_name(0)}")
        device = 0  # 使用第一个GPU设备
    else:
        print("CUDA不可用，将使用CPU进行训练")
        device = 'cpu'
    
    # 获取当前脚本所在的绝对路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 清除缓存文件，强制重新扫描数据集
    cache_files = [
        os.path.join(current_dir, 'dataset/my/train/img.cache'),
        os.path.join(current_dir, 'dataset/my/val/img.cache'),
        os.path.join(current_dir, 'dataset/my/test/img.cache')
    ]
    
    for cache_file in cache_files:
        if os.path.exists(cache_file):
            print(f"删除缓存文件: {cache_file}")
            os.remove(cache_file)
    
    # 将标签文件复制到图像目录中
    datasets = ['train', 'val', 'test']
    for dataset in datasets:
        img_dir = os.path.join(current_dir, f'dataset/{dataset}/img')
        labels_dir = os.path.join(current_dir, f'dataset/{dataset}/labels')
        
        if not os.path.exists(img_dir) or not os.path.exists(labels_dir):
            continue
            
        print(f"正在将 {dataset} 集标签文件复制到图像目录...")
        label_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]
        
        for label_file in label_files:
            src_path = os.path.join(labels_dir, label_file)
            dst_path = os.path.join(img_dir, label_file)
            shutil.copy2(src_path, dst_path)
        
        print(f"已复制 {len(label_files)} 个标签文件到 {img_dir}")

    # 步骤 1: 从自定义的 .yaml 文件构建新模型
    # 这会创建一个结构正确但权重是随机初始化的模型
    print("从 yolov11_improved.yaml 构建模型结构...")
    model_yaml = os.path.join(current_dir, 'ultralytics-main/ultralytics/models/yolov11n_base.yaml')
    model = YOLO(model_yaml)

    # 步骤 2: 加载预训练权重
    # .load() 方法会智能地将 'yolo11n.pt' 文件中与新模型结构匹配的层的权重加载进来
    # 对于不匹配的层（比如改动的检测头），会保持随机初始化
    print("加载预训练权重 yolo11n.pt...")
    weights_path = os.path.join(current_dir, 'models/yolo11n.pt')
    model = model.load(weights_path)

    # 步骤 3: 开始训练
    # 所有命令行参数在这里以函数参数的形式传入
    print("开始训练...")
    data_yaml = os.path.join(current_dir, 'dataset/dataset.yaml')
    model.train(
        data=data_yaml,
        epochs=100,
        patience=30,
        # imgsz=1280,
        workers=4,
        batch=16,
        project=os.path.join(current_dir, 'runs/my_train'),  # 指定输出目录
        name='yolov11_v1.2',  # 指定本次实验的名称
        device=device,  # 使用检测到的设备
        exist_ok=True   # 允许覆盖同名实验目录
    )

if __name__ == '__main__':
    main() 