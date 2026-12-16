#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import os
import time
from ultralytics import YOLO
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy


class ReIDDatasetBuilder(Node):
    def __init__(self):
        super().__init__('reid_dataset_builder')

        self.declare_parameter('input_topic', '/camera_58/image_raw')
        self.declare_parameter('model_path', 'yolov8n-seg.pt')
        self.declare_parameter('output_dir', './reid_dataset')
        self.declare_parameter('save_interval', 0.5)
        self.declare_parameter('min_bbox_area', 1500)
        self.declare_parameter('target_size', [128, 256])
        self.declare_parameter('preprocess_mode', 'adaptive')  # native/dataset/adaptive

        self.input_topic = self.get_parameter('input_topic').value
        self.model_path = self.get_parameter('model_path').value
        self.output_dir = self.get_parameter('output_dir').value
        self.save_interval = self.get_parameter('save_interval').value
        self.min_bbox_area = self.get_parameter('min_bbox_area').value
        self.target_size = self.get_parameter('target_size').value
        self.preprocess_mode = self.get_parameter('preprocess_mode').value

        self.model = YOLO(self.model_path)
        self.bridge = CvBridge()
        self.last_save_time = {}
        self.pad_colors = {}   # adaptive: track_id -> (B,G,R)

        os.makedirs(self.output_dir, exist_ok=True)
        self.get_logger().info(f"数据集将保存在: {os.path.abspath(self.output_dir)}, "
                               f"mode={self.preprocess_mode}, size={self.target_size}")

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        self.sub = self.create_subscription(
            Image, self.input_topic, self.image_callback, sensor_qos
        )

    def parse_nv12_message(self, msg):
        width = msg.width
        total_bytes = len(msg.data)
        height = (total_bytes // (width * 3 // 2)
                  if total_bytes % (width * 3 // 2) == 0 else msg.height)
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((height * 3 // 2, width))
        return arr, width, height

    def compute_adaptive_pad_color(self, crop_bgr, mask_bool=None):
        if crop_bgr is None or crop_bgr.size == 0:
            return (128, 128, 128)
        pixels = crop_bgr[mask_bool] if mask_bool is not None and np.any(mask_bool) \
            else crop_bgr.reshape(-1, 3)
        if pixels.size == 0:
            return (128, 128, 128)
        mean_bgr = pixels.mean(axis=0)
        b = 0.114 * mean_bgr[0] + 0.587 * mean_bgr[1] + 0.299 * mean_bgr[2]
        if b > 160:
            return (20, 20, 20)
        if b < 80:
            return (230, 230, 230)
        return (128, 128, 128)

    def prepare_crop(self, bgr_img, bbox, mask_bool, track_id):
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(bgr_img.shape[1], int(x2)), min(bgr_img.shape[0], int(y2))
        if x2 <= x1 or y2 <= y1:
            return None

        if self.preprocess_mode == 'dataset':
            masked = np.zeros_like(bgr_img)
            if mask_bool is not None:
                masked[mask_bool] = bgr_img[mask_bool]
            crop = masked[y1:y2, x1:x2]
        elif self.preprocess_mode == 'adaptive':
            crop_raw = bgr_img[y1:y2, x1:x2]
            crop_mask = None if mask_bool is None else mask_bool[y1:y2, x1:x2]
            if track_id not in self.pad_colors:
                self.pad_colors[track_id] = self.compute_adaptive_pad_color(crop_raw, crop_mask)
            pad_color = self.pad_colors[track_id]
            canvas = np.full_like(bgr_img, pad_color)
            if mask_bool is not None:
                canvas[mask_bool] = bgr_img[mask_bool]
            crop = canvas[y1:y2, x1:x2]
        else:  # native
            crop = bgr_img[y1:y2, x1:x2]

        if crop.size == 0:
            return None
        return cv2.resize(crop, tuple(self.target_size), interpolation=cv2.INTER_LINEAR)

    def image_callback(self, msg):
        try:
            if msg.encoding.lower() == 'nv12':
                nv12, w, h = self.parse_nv12_message(msg)
                bgr_img = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
            else:
                bgr_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                h, w = bgr_img.shape[:2]

            results = self.model.track(bgr_img, persist=True, classes=[0], verbose=False)
            if not results or results[0].boxes is None:
                return
            result = results[0]
            if result.boxes.id is None:
                return

            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            track_ids = result.boxes.id.cpu().numpy().astype(int)
            masks = result.masks.data.cpu().numpy() if result.masks is not None else None

            current_time = time.time()

            for i, (box, track_id) in enumerate(zip(boxes, track_ids)):
                x1, y1, x2, y2 = box
                if (x2 - x1) * (y2 - y1) < self.min_bbox_area:
                    continue
                if track_id in self.last_save_time and \
                        current_time - self.last_save_time[track_id] < self.save_interval:
                    continue

                mask_bool = None
                if masks is not None and i < len(masks):
                    m = cv2.resize(masks[i], (w, h), interpolation=cv2.INTER_NEAREST)
                    mask_bool = m > 0.5

                crop = self.prepare_crop(bgr_img, (x1, y1, x2, y2), mask_bool, track_id)
                if crop is None:
                    continue

                id_dir = os.path.join(self.output_dir, f"id_{track_id:04d}")
                os.makedirs(id_dir, exist_ok=True)
                filename = os.path.join(id_dir, f"{current_time:.3f}.jpg")
                cv2.imwrite(filename, crop)

                self.last_save_time[track_id] = current_time
                self.get_logger().info(f"保存图片: ID {track_id} -> {filename}")
        except Exception as e:
            self.get_logger().error(f"处理图像失败: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = ReIDDatasetBuilder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("停止收集数据")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
