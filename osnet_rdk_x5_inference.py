# osnet_rdk_x5_inference.py
import cv2
import numpy as np
import os
import time
from hobot_dnn import pyeasy_dnn as dnn


class OSNetRDKX5Inference:
    def __init__(self, bin_model_path, input_size=(128, 256)):
        """
        初始化 OSNet RDK X5 推理器

        参数:
            bin_model_path: 量化后的 .bin 模型路径
            input_size: 输入图像尺寸 (width, height)，默认 (128, 256)
        """
        self.input_size = input_size
        self.width, self.height = input_size

        if not os.path.exists(bin_model_path):
            raise FileNotFoundError(f"模型文件不存在: {bin_model_path}")

        start_time = time.time()
        try:
            self.models = dnn.load(bin_model_path)
            self.model = self.models[0]
        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}")

        print(f"RDK X5模型加载成功: {bin_model_path}")
        print(f"模型加载耗时: {(time.time() - start_time) * 1000:.2f}ms")

        try:
            self.input_tensor = self.model.inputs[0]
            self.output_tensor = self.model.outputs[0]

            input_shape = self.input_tensor.properties.shape
            output_shape = self.output_tensor.properties.shape

            print(f"输入形状: {input_shape}")
            print(f"输出形状: {output_shape}")
            print(f"输入数据类型: {self.input_tensor.properties.dtype}")
            print(f"输出数据类型: {self.output_tensor.properties.dtype}")
        except Exception as e:
            print(f"获取模型信息失败: {e}")

        # 性能统计
        self.total_preprocess_time = 0.0
        self.total_inference_time = 0.0
        self.process_count = 0

    def bgr2nv12_correct(self, image):
        """
        BGR 图像 -> NV12 uint8
        向量化 UV 交错，避免 Python 双层循环
        """
        resized = cv2.resize(image, self.input_size, interpolation=cv2.INTER_LINEAR)
        height, width = resized.shape[:2]

        yuv = cv2.cvtColor(resized, cv2.COLOR_BGR2YUV)

        nv12 = np.zeros((height * 3 // 2, width), dtype=np.uint8)
        nv12[:height, :] = yuv[:, :, 0]

        u = cv2.resize(yuv[:, :, 1], (width // 2, height // 2),
                       interpolation=cv2.INTER_LINEAR)
        v = cv2.resize(yuv[:, :, 2], (width // 2, height // 2),
                       interpolation=cv2.INTER_LINEAR)

        uv = np.empty((height // 2, width), dtype=np.uint8)
        uv[:, 0::2] = u
        uv[:, 1::2] = v
        nv12[height:, :] = uv

        return nv12

    def preprocess_image(self, image):
        start_time = time.time()
        nv12 = self.bgr2nv12_correct(image)
        processed = np.expand_dims(nv12, axis=0)
        self.total_preprocess_time += (time.time() - start_time) * 1000
        return processed

    def preprocess_batch(self, images):
        processed_images = []
        for img in images:
            nv12 = self.bgr2nv12_correct(img)
            processed_images.append(nv12)
        return np.array(processed_images)

    def extract_features(self, image):
        try:
            input_tensor = self.preprocess_image(image)

            start_time = time.time()
            outputs = self.model.forward(input_tensor)
            self.total_inference_time += (time.time() - start_time) * 1000
            self.process_count += 1

            if hasattr(outputs[0], 'buffer'):
                features = outputs[0].buffer
            else:
                features = outputs[0]

            features = np.squeeze(features)
            if features.ndim > 1:
                features = features.flatten()

            return features
        except Exception as e:
            print(f"特征提取错误: {e}")
            import traceback
            traceback.print_exc()
            raise

    def extract_features_batch(self, images):
        try:
            input_tensor = self.preprocess_batch(images)

            start_time = time.time()
            outputs = self.model.forward(input_tensor)
            self.total_inference_time += (time.time() - start_time) * 1000
            self.process_count += len(images)

            if hasattr(outputs[0], 'buffer'):
                features = outputs[0].buffer
            else:
                features = outputs[0]

            if features.ndim == 4:
                features = features.reshape(features.shape[0], features.shape[1])

            return features
        except Exception as e:
            print(f"批量特征提取错误: {e}")
            import traceback
            traceback.print_exc()
            raise

    def extract_features_from_bboxes(self, bboxes, ori_img, input_format='tlwh'):
        bboxes = bboxes.copy()
        img_h, img_w = ori_img.shape[:2]

        if input_format == 'tlwh':
            bboxes[:, 2] = bboxes[:, 0] + bboxes[:, 2]
            bboxes[:, 3] = bboxes[:, 1] + bboxes[:, 3]

        crops = []
        for box in bboxes:
            x1, y1, x2, y2 = box.round().astype('int')
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            if x2 > x1 and y2 > y1:
                crops.append(ori_img[y1:y2, x1:x2])

        if not crops:
            return np.array([]), []

        features = self.extract_features_batch(crops)
        return features, crops

    def compute_similarity(self, features1, features2):
        if features1 is None or features2 is None:
            return 0.0

        if len(features1.shape) == 1:
            norm1 = np.linalg.norm(features1)
            norm2 = np.linalg.norm(features2)
            if norm1 > 0 and norm2 > 0:
                return float(np.dot(features1 / norm1, features2 / norm2))
            return 0.0

        norm1 = np.linalg.norm(features1, axis=1, keepdims=True)
        norm2 = np.linalg.norm(features2, axis=1, keepdims=True)
        f1 = features1 / np.where(norm1 > 0, norm1, 1)
        f2 = features2 / np.where(norm2 > 0, norm2, 1)
        return np.dot(f1, f2.T)

    def get_performance_stats(self):
        if self.process_count == 0:
            return {
                'avg_preprocess_time': 0,
                'avg_inference_time': 0,
                'avg_total_time': 0,
                'total_process_count': 0,
            }

        pre = self.total_preprocess_time / self.process_count
        inf = self.total_inference_time / self.process_count
        return {
            'avg_preprocess_time': pre,
            'avg_inference_time': inf,
            'avg_total_time': pre + inf,
            'total_process_count': self.process_count,
        }


if __name__ == "__main__":
    rdk_inference = OSNetRDKX5Inference(
        bin_model_path="osnet_x1_0_128x256_nv12.bin",
        input_size=(128, 256)
    )

    image1 = cv2.imread("id_data/id_0003/1797232165.990.jpg")
    image2 = cv2.imread("id_data/id_0007/1797232844.880.jpg")

    if image1 is not None:
        print(f"原始图像形状: {image1.shape}")
        features1 = rdk_inference.extract_features(image1)
        print(f"特征向量形状: {features1.shape}")
        print(f"特征向量范数: {np.linalg.norm(features1)}")
        print(f"特征数据类型: {features1.dtype}")
    else:
        print("无法加载图像1")

    if image2 is not None:
        features2 = rdk_inference.extract_features(image2)
        print(f"特征向量形状: {features2.shape}")
        print(f"特征向量范数: {np.linalg.norm(features2)}")
    else:
        print("无法加载图像2")

    if image1 is not None and image2 is not None:
        similarity = rdk_inference.compute_similarity(features1, features2)
        print(f"相似度: {similarity:.4f}")

    stats = rdk_inference.get_performance_stats()
    print("\n性能统计:")
    print(f"平均预处理时间: {stats['avg_preprocess_time']:.2f}ms")
    print(f"平均推理时间: {stats['avg_inference_time']:.2f}ms")
    print(f"平均总时间: {stats['avg_total_time']:.2f}ms")
    print(f"总处理次数: {stats['total_process_count']}")