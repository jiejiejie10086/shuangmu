import os
import cv2
import time
import argparse
import sys
import torch
# 👇 替换为你的实际 ultralytics 源码路径
ULTRALYTICS_PATH = "E:/PHD/anti_uav/detection/ultralytics-main"
if os.path.exists(ULTRALYTICS_PATH):
    sys.path.insert(0, ULTRALYTICS_PATH)
else:
    raise RuntimeError(f"ultralytics source path not found: {ULTRALYTICS_PATH}")

from ultralytics import YOLO
import numpy as np


class YOLOInfer:
    def __init__(self, weights_path, conf_thres=0.25, iou_thres=0.45):
        print(f"Loading model from {weights_path}...")
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(weights_path)
        self.model.to(self.device)  # 确保模型在正确的设备上
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        print(f"Using device: {self.device}")
        if self.device == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Model loaded. Classes: {self.model.names}")

        # ✅ 新增：Warm-up 推理（避免首次高延迟）
        print("Warming up model...")
        warmup_img = torch.zeros(1, 3, 640, 640).to(self.device)  # 模拟输入
        _ = self.model(warmup_img, verbose=False)
        print("Warm-up completed.")

    def process_frame(self, frame):
        """
        处理单帧图像
        :param frame: BGR numpy array (H, W, 3)
        :return: (annotated_frame, detections, latency_ms)
            - detections: list of dict with keys: cls_id, class_name, conf, xywh (center_x, center_y, w, h)
        """
        start_time = time.time()
        with torch.no_grad():
            results = self.model(
                source=frame,
                conf=self.conf_thres,
                iou=self.iou_thres,
                device=self.device,
                verbose=False
            )
        latency_ms = (time.time() - start_time) * 1000

        result = results[0]
        annotated_frame = result.plot()  # 带框的BGR图像

        detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                xywh = box.xywh[0].cpu().numpy()  # [x_center, y_center, width, height]
                class_name = self.model.names[cls_id]

                detections.append({
                    'cls_id': cls_id,
                    'class_name': class_name,
                    'conf': conf,
                    'xywh': xywh.copy()  # shape (4,)
                })

                # 打印中心点信息（用于调试/日志）
                xc, yc, w, h = xywh
                print(f"  → Target: {class_name} | "
                      f"Center: ({xc:.1f}, {yc:.1f}) | "
                      f"W×H: {w:.1f}×{h:.1f} | "
                      f"Conf: {conf:.3f}")

        print(f"✅ Frame processed in {latency_ms:.2f} ms | Detections: {len(detections)}")
        return annotated_frame, detections, latency_ms
    # 在process_frame方法后面添加新方法
    def process_batch(self, left_frame, right_frame):
        """
        批处理左右两张图片
        """
        start_time = time.time()
        
        # 构建batch [2, H, W, 3]
        batch = np.stack([left_frame, right_frame])
        
        with torch.no_grad():
            results = self.model(
                source=batch,
                conf=self.conf_thres,
                iou=self.iou_thres,
                device=self.device,
                verbose=False
            )
        
        latency_ms = (time.time() - start_time) * 1000
        
        # 分别处理左右结果
        left_result = results[0]
        right_result = results[1]
        
        return left_result, right_result, latency_ms

    def run_on_image(self, image_path, save_output=True):
        """处理单张图像"""
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError("Failed to load image")
        annotated, dets, lat = self.process_frame(frame)
        if save_output:
            out_path = os.path.splitext(image_path)[0] + "_yolo.jpg"
            cv2.imwrite(out_path, annotated)
            print(f"Saved result to {out_path}")
        return dets, lat

    def run_on_video(self, video_path, output_video=None, show=False):
        """处理视频（逐帧），可选保存输出视频"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        # 获取视频属性
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 视频写入器（可选）
        out_writer = None
        if output_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        frame_idx = 0
        total_latency = 0.0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            print(f"\n--- Frame {frame_idx + 1}/{total_frames} ---")
            annotated, detections, latency = self.process_frame(frame)
            total_latency += latency

            if out_writer:
                out_writer.write(annotated)
            if show:
                cv2.imshow('YOLO Inference', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            frame_idx += 1

        cap.release()
        if out_writer:
            out_writer.release()
        if show:
            cv2.destroyAllWindows()

        avg_latency = total_latency / frame_idx if frame_idx > 0 else 0
        print(f"\n📊 Video finished. Avg latency: {avg_latency:.2f} ms/frame")

        return avg_latency


def main():
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"Current GPU: {torch.cuda.get_device_name(0)}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    WEIGHTS_PATH = r"E:\PHD\anti_uav\detection\runs\my_train\yolov11_v1.2\weights\best.pt"
    # INPUT_PATH = 'dataset/my/test/img/00150.jpg'
    LEFT_INPUT_PATH = r'E:\PHD\anti_uav\Dataset\my\11_2_left\video\11.40.avi'
    RIGHT_INPUT_PATH = r'E:\PHD\anti_uav\Dataset\my\11_2_right\video\11.40.avi'

    parser = argparse.ArgumentParser(description="Minimal YOLO Inference for Deployment")
    parser.add_argument('--weights', type=str, default = WEIGHTS_PATH, help='Path to .pt model file')
    parser.add_argument('--input', type=str, default = LEFT_INPUT_PATH, help='Path to image or video file')
    parser.add_argument('--output', type=str, default= None, help='Output video path (for video input)')
    parser.add_argument('--show', action='store_true', help='Show real-time video (video mode only)')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IOU threshold')

    args = parser.parse_args()

    # 初始化推理器
    infer = YOLOInfer(weights_path=args.weights, conf_thres=args.conf, iou_thres=args.iou)

    # 判断输入类型
    if args.input.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        print("🖼️  Processing single image...")
        detections, latency = infer.run_on_image(args.input)
        print(f"\n🎯 Total targets: {len(detections)} | Latency: {latency:.2f} ms")
    elif args.input.lower().endswith(('.avi', '.mp4', '.mov', '.mkv')):
        print("🎥 Processing video...")
        avg_lat = infer.run_on_video(args.input, output_video=args.output, show=args.show)
    else:
        raise ValueError("Unsupported input format. Use image (.jpg/.png) or video (.avi/.mp4).")


if __name__ == "__main__":
    main()