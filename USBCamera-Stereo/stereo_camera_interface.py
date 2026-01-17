# 导入必要的库
import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
import datetime
import os
from typing import Optional, Tuple

# 相机参数配置
CAMERA_LEFT_ID  = 2          # 左相机ID
CAMERA_RIGHT_ID = 1         # 右相机ID
RESOLUTION = (1920, 1080)   # 相机分辨率
FPS = 30                    # 帧率

# 曝光度设置（-1表示使用自动曝光，正数表示固定曝光值）
EXPOSURE = -1               # 曝光度值，-1表示自动曝光

# 视频保存配置
SAVE_PATH = r"./saved_video"           # 保存路径，修正拼写错误
VIDEO_CODEC = cv2.VideoWriter_fourcc(*'XVID')  # 视频编码格式

class StereoCameraInterface:
    def __init__(self, root):
        self.root = root
        self.root.title("双目相机显示界面")
        
        # 拍摄状态
        self.is_recording = False
        self.video_writer_left = None
        self.video_writer_right = None
        
        # 相机初始化状态
        self.camera_initialized = False
        
        # 初始化相机
        try:
            # 确保保存路径存在
            os.makedirs(SAVE_PATH, exist_ok=True)
            
            # 初始化左相机
            self.cap_left = cv2.VideoCapture(CAMERA_LEFT_ID)
            if not self.cap_left.isOpened():
                raise Exception(f"无法打开左相机 (ID: {CAMERA_LEFT_ID})")
            
            # 初始化右相机
            self.cap_right = cv2.VideoCapture(CAMERA_RIGHT_ID)
            if not self.cap_right.isOpened():
                raise Exception(f"无法打开右相机 (ID: {CAMERA_RIGHT_ID})")
            
            # 设置相机参数
            self.cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
            self.cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])
            self.cap_left.set(cv2.CAP_PROP_FPS, FPS)
            
            self.cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
            self.cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])
            self.cap_right.set(cv2.CAP_PROP_FPS, FPS)
            
            # 设置曝光度
            if EXPOSURE != -1:
                # 固定曝光度
                self.cap_left.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 关闭自动曝光
                self.cap_left.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)
                self.cap_right.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 关闭自动曝光
                self.cap_right.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)
                print(f"已设置固定曝光度: {EXPOSURE}")
            else:
                # 使用自动曝光
                self.cap_left.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # 开启自动曝光
                self.cap_right.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # 开启自动曝光
                print("使用自动曝光")
            
            # 获取实际的相机参数
            actual_width_left = int(self.cap_left.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height_left = int(self.cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps_left = self.cap_left.get(cv2.CAP_PROP_FPS)
            
            actual_width_right = int(self.cap_right.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height_right = int(self.cap_right.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps_right = self.cap_right.get(cv2.CAP_PROP_FPS)
            
            print(f"左相机已初始化: {actual_width_left}×{actual_height_left}, {actual_fps_left:.1f} FPS")
            print(f"右相机已初始化: {actual_width_right}×{actual_height_right}, {actual_fps_right:.1f} FPS")
            
            self.camera_initialized = True
            
        except Exception as e:
            print(f"相机初始化失败: {e}")
            self.camera_initialized = False
        
        # 创建GUI组件
        self.create_widgets()
        
        # 添加窗口关闭事件处理
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # 开始显示线程
        self.show_frame()
    
    def create_widgets(self):
        # 创建主框架
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 创建图像显示区域
        image_frame = tk.Frame(main_frame)
        image_frame.pack(fill=tk.BOTH, expand=True)
        
        # 左相机显示
        self.left_label = tk.Label(image_frame)
        self.left_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        # 右相机显示
        self.right_label = tk.Label(image_frame)
        self.right_label.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        # 创建按钮区域
        button_frame = tk.Frame(main_frame, height=50)
        button_frame.pack(fill=tk.X, pady=10)
        
        # 拍摄/停止按钮
        self.record_button = tk.Button(button_frame, text="开始拍摄", command=self.toggle_recording, 
                                     font=("Arial", 14), width=15, height=2, bg="green", fg="white")
        # 使用side=tk.TOP和expand=True来居中按钮
        self.record_button.pack(side=tk.TOP, padx=10, pady=5, expand=True)
    
    def toggle_recording(self):
        if self.is_recording:
            # 停止拍摄
            self.is_recording = False
            self.record_button.config(text="开始拍摄", bg="green")
            
            # 释放视频写入器
            try:
                if self.video_writer_left is not None:
                    self.video_writer_left.release()
                    self.video_writer_left = None
                if self.video_writer_right is not None:
                    self.video_writer_right.release()
                    self.video_writer_right = None
                print("拍摄已停止")
            except Exception as e:
                print(f"停止拍摄时发生错误: {e}")
        else:
            # 开始拍摄
            if not self.camera_initialized:
                print("相机未初始化，无法开始拍摄")
                return
                
            try:
                self.is_recording = True
                self.record_button.config(text="停止拍摄", bg="red")
                
                # 生成时间戳文件名
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                # 确保路径分隔符正确
                left_video_file = os.path.join(SAVE_PATH, f"left_{timestamp}.avi")
                right_video_file = os.path.join(SAVE_PATH, f"right_{timestamp}.avi")
                
                # 创建视频写入器，确保分辨率为1920×1080
                self.video_writer_left = cv2.VideoWriter(left_video_file, VIDEO_CODEC, FPS, RESOLUTION)
                self.video_writer_right = cv2.VideoWriter(right_video_file, VIDEO_CODEC, FPS, RESOLUTION)
                
                # 检查视频写入器是否成功创建
                if not self.video_writer_left.isOpened():
                    raise Exception(f"无法创建左视频写入器: {left_video_file}")
                if not self.video_writer_right.isOpened():
                    raise Exception(f"无法创建右视频写入器: {right_video_file}")
                
                print(f"开始拍摄，视频文件将保存为: {left_video_file} 和 {right_video_file}")
                print(f"视频分辨率: {RESOLUTION[0]}×{RESOLUTION[1]}")
                print(f"帧率: {FPS} FPS")
            except Exception as e:
                print(f"开始拍摄时发生错误: {e}")
                # 恢复初始状态
                self.is_recording = False
                self.record_button.config(text="开始拍摄", bg="green")
                if self.video_writer_left is not None:
                    self.video_writer_left.release()
                    self.video_writer_left = None
                if self.video_writer_right is not None:
                    self.video_writer_right.release()
                    self.video_writer_right = None
    
    def show_frame(self):
        # 只有相机初始化成功才处理帧
        if self.camera_initialized:
            try:
                # 读取左右相机帧
                ret_left, frame_left = self.cap_left.read()
                ret_right, frame_right = self.cap_right.read()
                
                if ret_left and ret_right:
                    # 保存视频
                    if self.is_recording:
                        try:
                            # 确保写入的帧分辨率为1920×1080
                            if frame_left.shape[:2] != (RESOLUTION[1], RESOLUTION[0]):
                                frame_left = cv2.resize(frame_left, RESOLUTION)
                            if frame_right.shape[:2] != (RESOLUTION[1], RESOLUTION[0]):
                                frame_right = cv2.resize(frame_right, RESOLUTION)
                            
                            self.video_writer_left.write(frame_left)
                            self.video_writer_right.write(frame_right)
                        except Exception as e:
                            print(f"保存视频时发生错误: {e}")
                            # 停止拍摄
                            self.toggle_recording()
                    
                    # 调整图像大小以适应窗口显示
                    try:
                        display_frame_left = cv2.resize(frame_left, (800, 450))
                        display_frame_right = cv2.resize(frame_right, (800, 450))
                        
                        # 转换为RGB格式
                        display_frame_left = cv2.cvtColor(display_frame_left, cv2.COLOR_BGR2RGB)
                        display_frame_right = cv2.cvtColor(display_frame_right, cv2.COLOR_BGR2RGB)
                        
                        # 转换为Tkinter可用的图像格式
                        left_image = Image.fromarray(display_frame_left)
                        right_image = Image.fromarray(display_frame_right)
                        
                        left_photo = ImageTk.PhotoImage(image=left_image)
                        right_photo = ImageTk.PhotoImage(image=right_image)
                        
                        # 更新标签
                        self.left_label.configure(image=left_photo)
                        self.right_label.configure(image=right_photo)
                        
                        self.left_label.image = left_photo
                        self.right_label.image = right_photo
                    except Exception as e:
                        print(f"显示图像时发生错误: {e}")
                else:
                    print("无法获取相机帧")
            except Exception as e:
                print(f"处理帧时发生错误: {e}")
        
        # 保持指定的帧率更新界面
        self.root.after(int(1000/FPS), self.show_frame)
    
    def on_closing(self):
        """窗口关闭事件处理"""
        # 停止拍摄
        if self.is_recording:
            self.toggle_recording()
        
        # 释放相机资源
        try:
            if hasattr(self, 'cap_left') and self.cap_left is not None:
                self.cap_left.release()
            if hasattr(self, 'cap_right') and self.cap_right is not None:
                self.cap_right.release()
        except Exception as e:
            print(f"释放相机资源时发生错误: {e}")
        
        # 关闭窗口，检查窗口是否还存在
        try:
            if self.root.winfo_exists():
                self.root.destroy()
        except Exception as e:
            print(f"关闭窗口时发生错误: {e}")
    
    def __del__(self):
        # 确保资源被释放，但避免在应用销毁后调用Tkinter方法
        try:
            # 只释放相机资源，不调用destroy方法
            if hasattr(self, 'cap_left') and self.cap_left is not None:
                self.cap_left.release()
            if hasattr(self, 'cap_right') and self.cap_right is not None:
                self.cap_right.release()
        except Exception as e:
            print(f"释放相机资源时发生错误: {e}")

if __name__ == "__main__":
    try:
        # 创建Tkinter根窗口
        root = tk.Tk()
        
        # 实例化相机界面类
        app_instance = StereoCameraInterface(root)
        
        # 设置窗口大小
        window_width = 1650
        window_height = 550
        root.geometry(f"{window_width}x{window_height}")
        
        # 运行主事件循环
        root.mainloop()
    except Exception as e:
        print(f"程序运行时发生错误: {e}")
        import traceback
        traceback.print_exc()