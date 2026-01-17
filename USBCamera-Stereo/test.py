import os
import cv2
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import glob
import sys
import shutil

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
# 解决负号显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False

# 添加项目路径到Python路径
project_root = r'E:\PHD\anti_uav\detection'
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
    print("请安装 ultralytics: e:\\anti_yolo13\\python.exe -m pip install ultralytics")
    sys.exit(1)

class ImprovedYOLOTester:
    def __init__(self, weights_path, cfg_path=None, conf_threshold=0.25, iou_threshold=0.45):
        """
        初始化改进版YOLO测试器
        
        Args:
            weights_path: 模型权重文件路径
            cfg_path: 模型配置文件路径（yaml格式）
            conf_threshold: 置信度阈值
            iou_threshold: IOU阈值
        """
        self.weights_path = weights_path
        self.cfg_path = cfg_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.load_model()
    
    def load_model(self):
        """加载改进版YOLO模型 - 使用与训练相同的方式"""
        try:
            print(f"正在加载改进模型...")
            print(f"权重文件: {self.weights_path}")
            
            if self.cfg_path and os.path.exists(self.cfg_path):
                print(f"配置文件: {self.cfg_path}")
                # 使用与训练相同的方式：从yaml构建模型，然后加载权重
                self.model = YOLO(self.cfg_path).load(self.weights_path)
            else:
                print("警告: 未找到配置文件，直接加载权重")
                self.model = YOLO(self.weights_path)
            
            print(f"模型加载成功! 使用设备: {self.device}")
            
            # 修复：正确获取模型类别信息
            if hasattr(self.model, 'names'):
                print(f"模型类别: {self.model.names}")
            else:
                print("警告: 无法获取模型类别名称")
                
            # 修复：正确获取类别数量
            if hasattr(self.model.model, 'nc'):
                self.nc = self.model.model.nc
            elif hasattr(self.model, 'nc'):
                self.nc = self.model.nc
            else:
                self.nc = len(self.model.names) if hasattr(self.model, 'names') else 0
                print(f"警告: 无法直接获取类别数量，从names推断: {self.nc}")
            
            print(f"模型类别数量: {self.nc}")
            
        except Exception as e:
            print(f"模型加载失败: {e}")
            raise
    
    def predict_image(self, image_path, save_path=None, show=True):
        """
        对单张图像进行预测
        
        Args:
            image_path: 输入图像路径
            save_path: 结果保存路径
            show: 是否显示结果
            
        Returns:
            results: 预测结果
        """
        try:
            # 读取图像
            image = Image.open(image_path)
            
            # 进行预测
            results = self.model.predict(
                source=image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False
            )
            
            # 处理结果
            if len(results) > 0:
                result = results[0]
                
                # 显示结果
                if show:
                    self.display_result(result, image_path)
                
                # 保存结果
                if save_path:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    result.save(filename=save_path)
                    print(f"结果已保存到: {save_path}")
                
                return result
            else:
                print("未检测到目标")
                return None
                
        except Exception as e:
            print(f"预测失败: {e}")
            return None
    
    def predict_video(self, video_path, output_dir=None, show=False):
        """
        对视频进行预测 (使用stream=True优化内存)
        
        Args:
            video_path: 视频文件路径
            output_dir: 输出视频的目录 (注意：不是文件名)
            show: 是否实时显示处理过程
        """
        try:
            print(f"开始处理视频: {os.path.basename(video_path)}...")
            
            # 使用stream=True来避免内存累积
            results_generator = self.model.predict(
                source=video_path,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                save=output_dir is not None,  # 如果指定了输出目录，则保存视频
                project=output_dir if output_dir else "runs/detect/predict_video",
                name=os.path.splitext(os.path.basename(video_path))[0], # 以视频名作为子文件夹名
                stream=True,  # 关键修改：使用生成器模式
                verbose=False
            )
            
            frame_count = 0
            # 遍历生成器，让ultralytics内部处理视频帧的写入
            for result in results_generator:
                frame_count += 1
                # 实时显示逻辑
                if show:
                    plotted_image = result.plot()
                    cv2.imshow('Video Stream', plotted_image)
                    # 按 'q' 键退出显示
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("用户中断显示。")
                        break
            
            if show:
                cv2.destroyAllWindows()
                
            print(f"视频处理完成，共处理 {frame_count} 帧。")
            
            if output_dir:
                # ultralytics自动保存的路径是 project/name
                save_path = os.path.join(output_dir, os.path.splitext(os.path.basename(video_path))[0])
                print(f"处理后的视频已保存到目录: {save_path}")
            
            return None # stream=True时，不返回具体的results列表
            
        except Exception as e:
            print(f"视频预测失败: {e}")
            return None

    def predict_folder(self, folder_path, output_dir=None, save_txt=False):
        """
        对文件夹中的所有图像进行批量预测 (使用stream=True优化内存)
        
        Args:
            folder_path: 图像文件夹路径
            output_dir: 输出目录
            save_txt: 是否保存txt标注文件
        """
        print(f"开始批量处理文件夹: {folder_path}")
        
        # 使用stream=True来避免内存累积
        results_generator = self.model.predict(
            source=folder_path,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            save=output_dir is not None,
            project=output_dir if output_dir else "runs/detect/predict_folder",
            name="predictions", # 在output_dir下创建一个子文件夹
            stream=True,  # 关键修改：使用生成器模式
            verbose=False
        )

        results_list = []
        if save_txt and output_dir:
            txt_dir = os.path.join(output_dir, 'labels')
            os.makedirs(txt_dir, exist_ok=True)

        # 遍历生成器，逐个处理结果
        for result in results_generator:
            results_list.append(result)
            print(f"已处理: {os.path.basename(result.path)}")

            if save_txt and output_dir:
                self.save_yolo_txt(result, result.path, txt_dir)
        
        print(f"\n批量处理完成，共处理 {len(results_list)} 张图像。")
        if output_dir:
            print(f"结果图像已保存到: {os.path.join(output_dir, 'predictions')}")
            if save_txt:
                print(f"标注文件已保存到: {txt_dir}")
        
        return results_list

    def display_result(self, result, image_path):
        """显示预测结果"""
        # 使用matplotlib显示结果
        plotted_image = result.plot()  # 这个返回的是numpy数组
        
        plt.figure(figsize=(12, 8))
        plt.imshow(plotted_image)
        plt.title(f"改进模型检测结果 - {os.path.basename(image_path)}")
        plt.axis('off')
        plt.tight_layout()
        plt.show()
        
        # 打印检测信息
        print(f"\n图像: {os.path.basename(image_path)}")
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            print(f"检测到 {len(boxes)} 个目标:")
            
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf = box.conf[0]
                bbox = box.xyxy[0].cpu().numpy()
                
                # 修复：使用模型名称获取类别名称
                class_name = self.model.names.get(cls_id, f"class_{cls_id}")
                
                print(f"  目标 {i+1}: {class_name} "
                      f"(置信度: {conf:.3f}), "
                      f"位置: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
        else:
            print("未检测到目标")
    
    def save_yolo_txt(self, result, image_path, output_dir):
        """保存YOLO格式的txt文件"""
        if result.boxes is None or len(result.boxes) == 0:
            return
        
        # 获取图像尺寸
        image = Image.open(image_path)
        img_width, img_height = image.size
        
        # 生成txt文件名
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        txt_path = os.path.join(output_dir, f"{base_name}.txt")
        
        with open(txt_path, 'w') as f:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                bbox = box.xyxyn[0].cpu().numpy()  # 归一化坐标
                
                # YOLO格式: class_id x_center y_center width height
                x_center = (bbox[0] + bbox[2]) / 2
                y_center = (bbox[1] + bbox[3]) / 2
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                
                f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        print(f"标注文件已保存: {txt_path}")
    
    def get_model_info(self):
        """获取模型信息"""
        if self.model is None:
            return "模型未加载"
        
        # 修复：正确获取模型信息
        model_type = type(self.model.model).__name__ if hasattr(self.model, 'model') else type(self.model).__name__
        
        info = {
            "模型类型": model_type,
            "类别数量": self.nc,  # 使用存储的nc值
            "类别名称": self.model.names if hasattr(self.model, 'names') else "未知",
            "设备": str(self.device),
            "配置文件": self.cfg_path if self.cfg_path else "未指定"
        }
        return info

def main():
    """主函数 - 提供交互式菜单选择测试类型"""
    # 获取当前脚本所在的绝对路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # --- 1. 配置通用参数 ---
    # 配置参数 - 使用与训练相同的路径结构
    WEIGHTS_PATH = r"E:\PHD\anti_uav\detection\runs\my_train\yolov11_v1.2\weights\best.pt"
    CFG_PATH = os.path.join(current_dir, "ultralytics-main", "ultralytics", "models", "yolov11n_base.yaml")
    if not os.path.exists(CFG_PATH):
        CFG_PATH = os.path.join(current_dir, "yolov11n_base.yaml")
    OUTPUT_DIR = os.path.join(current_dir, "test_results","1.2")
    
    if not os.path.exists(WEIGHTS_PATH):
        print(f"错误: 权重文件不存在: {WEIGHTS_PATH}")
        return
    if not os.path.exists(CFG_PATH):
        print(f"警告: 配置文件不存在: {CFG_PATH}")
        CFG_PATH = None

    tester = ImprovedYOLOTester(weights_path=WEIGHTS_PATH, cfg_path=CFG_PATH)
    
    print("\n=== 模型信息 ===")
    model_info = tester.get_model_info()
    for key, value in model_info.items():
        print(f"{key}: {value}")

    while True:
        print("\n" + "="*50)
        print("请选择测试模式:")
        print("1. 测试单张图像")
        print("2. 测试整个文件夹")
        print("3. 测试视频文件")
        print("0. 退出程序")
        print("="*50)
        
        choice = input("请输入选项 (0-3): ").strip()

        if choice == '1':
            TEST_IMAGE = input("请输入图像文件的完整路径: ").strip('"')
            if os.path.exists(TEST_IMAGE):
                print("\n=== 测试单张图像 ===")
                output_path = os.path.join(OUTPUT_DIR, "single_image", os.path.basename(TEST_IMAGE))
                tester.predict_image(TEST_IMAGE, save_path=output_path, show=True)
            else:
                print(f"\n错误: 图像文件不存在: {TEST_IMAGE}")

        elif choice == '2':
            TEST_FOLDER = input("请输入图像文件夹的完整路径: ").strip('"')
            if os.path.isdir(TEST_FOLDER):
                print("\n=== 批量测试文件夹 ===")
                output_dir = os.path.join(OUTPUT_DIR, "folder_batch")
                save_txt_option = input("是否保存YOLO格式的txt标注文件? (y/n): ").lower().strip() == 'y'
                tester.predict_folder(folder_path=TEST_FOLDER, output_dir=output_dir, save_txt=save_txt_option)
            else:
                print(f"\n错误: 文件夹不存在: {TEST_FOLDER}")

        elif choice == '3':
            TEST_VIDEO = input("请输入视频文件的完整路径: ").strip('"')
            if os.path.exists(TEST_VIDEO):
                print("\n=== 测试视频文件 ===")
                # 视频输出目录
                video_output_dir = os.path.join(OUTPUT_DIR, "video")
                
                print("视频处理中，请稍候... (按 'q' 键可退出实时显示)")
                # 注意：这里传入的是目录
                tester.predict_video(TEST_VIDEO, output_dir=video_output_dir, show=False) # 可以改为 show=True 来实时查看
            else:
                print(f"\n错误: 视频文件不存在: {TEST_VIDEO}")

        elif choice == '0':
            print("程序已退出。")
            break
        
        else:
            print("无效的选项，请重新输入。")

if __name__ == "__main__":
    main()
