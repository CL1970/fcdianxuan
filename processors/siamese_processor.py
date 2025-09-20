import cv2
import numpy as np
import base64
import os
from datetime import datetime
from keras.models import load_model
from keras.layers import Lambda
from keras import backend as K
from typing import List, Tuple, Dict, Optional


class SiameseProcessor:
    """孪生网络处理器，用于处理图像并返回匹配结果，包含图片切片保存功能"""
    
    # 静态变量存储模型，确保只加载一次
    _siamese_model = None
    
    # 配置参数
    resize_height: int = 52
    resize_width: int = 52
    siamese_weight: str = "./best.h5"
    yolo_weight: str = "./yolov3-tiny_17000.weights"
    yolo_cfg: str = "./yolov3-tiny.cfg"
    confidence_threshold: float = 0.1
    nms_threshold: float = 0.1
    save_slices: bool = True  # 是否保存切片
    slices_dir: str = "./image_slices"  # 切片保存目录

    @classmethod
    def _ensure_dir_exists(cls, dir_path: str) -> None:
        """确保目录存在，不存在则创建"""
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)

    @classmethod
    def _load_siamese_model(cls) -> None:
        """加载孪生网络模型，仅在首次调用时加载"""
        if cls._siamese_model is None:
            # 定义Lambda层
            def create_output_layer(x):
                return K.abs(x[0] - x[1])
            
            output_layer = Lambda(create_output_layer)
            cls._siamese_model = load_model(
                cls.siamese_weight, 
                custom_objects={'output_layer': output_layer}
            )

    @classmethod
    def _decode_base64_image(cls, base64_str: str) -> np.ndarray:
        """
        将Base64字符串解码为OpenCV图像
        
        参数:
            base64_str: 图片的Base64编码字符串
            
        返回:
            解码后的OpenCV图像(numpy数组)
        """
        try:
            # 移除Base64前缀（如果有）
            if 'base64,' in base64_str:
                base64_str = base64_str.split('base64,')[1]
            
            # 解码为二进制数据并转换为图像
            img_data = base64.b64decode(base64_str)
            np_arr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
            if img is None:
                raise ValueError("无法从Base64字符串创建图片")
                
            return img
        except Exception as e:
            raise ValueError(f"Base64解码失败: {str(e)}")

    @classmethod
    def _detect_objects(cls, img: np.ndarray) -> List[List[int]]:
        """
        使用YOLO模型检测图像中的目标
        
        参数:
            img: 输入图像
            
        返回:
            有效的边界框列表，每个边界框格式为[x, y, w, h]
        """
        # 加载YOLO模型
        yolo_net = cv2.dnn.readNet(cls.yolo_weight, cls.yolo_cfg)
        height, width, _ = img.shape
        
        # 预处理图片
        blob = cv2.dnn.blobFromImage(
            img, 0.00392, (416, 416), (0, 0, 0), True, crop=False
        )
        yolo_net.setInput(blob)
        outs = yolo_net.forward(yolo_net.getUnconnectedOutLayersNames())
        
        # 处理检测结果
        confidences: List[float] = []
        boxes: List[List[int]] = []
        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > cls.confidence_threshold:
                    # 计算边界框坐标
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
        
        # 非极大值抑制
        indexes = cv2.dnn.NMSBoxes(
            boxes, confidences, 
            score_threshold=cls.confidence_threshold,
            nms_threshold=cls.nms_threshold
        )
        
        # 提取有效的边界框
        return [boxes[i] for i in range(len(boxes)) if i in indexes]

    @classmethod
    def _split_and_sort_boxes(cls, boxes: List[List[int]]) -> Tuple[List[List[int]], List[List[int]]]:
        """
        将边界框分为上下两部分并分别排序
        
        参数:
            boxes: 边界框列表
            
        返回:
            上半部分和下半部分的边界框列表
        """
        if not boxes:
            return [], []
            
        # 按y坐标排序并分割为上下两部分
        mid_idx = len(boxes) // 2
        sorted_by_y = sorted(boxes, key=lambda x: x[1])
        
        # 上半部分按x坐标排序
        up_img = sorted(sorted_by_y[:mid_idx], key=lambda x: x[0])
        # 下半部分按x坐标排序
        down_img = sorted(sorted_by_y[mid_idx:], key=lambda x: x[0])
        
        return up_img, down_img

    @classmethod
    def _extract_regions(cls, img: np.ndarray, boxes: List[List[int]]) -> Dict[int, Tuple[np.ndarray, List[int]]]:
        """
        从图像中提取边界框对应的区域
        
        参数:
            img: 输入图像
            boxes: 边界框列表
            
        返回:
            区域字典，键为索引，值为(区域图像, 边界框)
        """
        regions: Dict[int, Tuple[np.ndarray, List[int]]] = {}
        for i, box in enumerate(boxes, 1):  # 从1开始索引
            x, y, w, h = box
            # 提取区域并归一化
            region = img[y:y+h, x:x+w].astype('float64') / 255.0
            regions[i] = (region, box)
        return regions

    @classmethod
    def _match_regions(cls, up_regions: Dict[int, Tuple[np.ndarray, List[int]]],
                      down_regions: Dict[int, Tuple[np.ndarray, List[int]]]) -> List[Tuple[List[int], int]]:
        """
        使用孪生网络匹配上下区域
        
        参数:
            up_regions: 上半部分区域
            down_regions: 下半部分区域
            
        返回:
            匹配结果列表，每个元素为(边界框, 匹配索引)
        """
        if not up_regions or not down_regions:
            return []
            
        # 确保模型已加载
        if cls._siamese_model is None:
            cls._load_siamese_model()
            
        new_list: List[Tuple[List[int], int]] = []
        confidence_rates: List[float] = []
        
        for _, down_data in down_regions.items():
            temp_confidences: List[float] = []
            down_region, down_box = down_data
            
            # 与每个上半部分区域进行对比
            for _, up_data in up_regions.items():
                up_region, _ = up_data
                
                # 调整图像大小并扩展维度
                down_img_resized = np.expand_dims(
                    cv2.resize(down_region, (cls.resize_width, cls.resize_height)), 
                    axis=0
                )
                up_img_resized = np.expand_dims(
                    cv2.resize(up_region, (cls.resize_width, cls.resize_height)), 
                    axis=0
                )
                
                # 预测相似度
                prediction = cls._siamese_model.predict(
                    [down_img_resized, up_img_resized],
                    verbose=0  # 关闭预测输出
                )
                temp_confidences.append(prediction[0][0])
            
            # 找到最匹配的索引
            max_confidence_idx = temp_confidences.index(max(temp_confidences))
            new_list.append((down_box, max_confidence_idx))
            confidence_rates.append(max(temp_confidences))
        
        # 处理重复匹配
        cls._resolve_duplicates(new_list, confidence_rates)
        
        # 按索引排序
        new_list.sort(key=lambda x: x[1])
        
        return new_list

    @classmethod
    def _resolve_duplicates(cls, matches: List[Tuple[List[int], int]], 
                           confidences: List[float]) -> None:
        """
        处理重复的匹配结果
        
        参数:
            matches: 匹配结果列表
            confidences: 每个匹配的置信度
        """
        for i in range(len(matches)):
            for j in range(len(matches)):
                if i != j and matches[i][1] == matches[j][1]:
                    # 置信度低的匹配项重新分配
                    if confidences[i] > confidences[j]:
                        matches[j] = (matches[j][0], matches[j][1] + 1)
                    else:
                        matches[i] = (matches[i][0], matches[i][1] + 1)

    @classmethod
    def _save_image_slices(cls, img: np.ndarray, up_regions: Dict[int, Tuple[np.ndarray, List[int]]],
                          matches: List[Tuple[List[int], int]]) -> None:
        """
        保存上半部分区域和匹配的下半部分区域切片
        
        参数:
            img: 原始图像
            up_regions: 上半部分区域字典
            matches: 匹配结果列表，包含下半部分边界框和匹配索引
        """
        if not cls.save_slices:
            return
            
        # 创建带时间戳的子目录，避免文件覆盖
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(cls.slices_dir, timestamp)
        cls._ensure_dir_exists(save_dir)
        
        # 保存上半部分切片
        up_dir = os.path.join(save_dir, "upper_regions")
        cls._ensure_dir_exists(up_dir)
        for idx, (region, box) in up_regions.items():
            x, y, w, h = box
            # 从原始图像提取（未归一化的）区域
            slice_img = img[y:y+h, x:x+w]
            # 保存切片
            save_path = os.path.join(up_dir, f"upper_{idx}.png")
            cv2.imwrite(save_path, slice_img)
        
        # 保存下半部分匹配的切片
        down_dir = os.path.join(save_dir, "lower_matches")
        cls._ensure_dir_exists(down_dir)
        for i, (box, match_idx) in enumerate(matches):
            x, y, w, h = box
            # 从原始图像提取区域
            slice_img = img[y:y+h, x:x+w]
            # 保存切片，文件名包含匹配的上半部分索引
            save_path = os.path.join(down_dir, f"lower_{i+1}_matches_{match_idx+1}.png")
            cv2.imwrite(save_path, slice_img)
            
        print(f"图片切片已保存至: {save_dir}")

    @classmethod
    def process_image(cls, base64_str: str) -> List[List[float]]:
        """
        处理Base64编码的图片并返回排序后的中心点坐标结果
        
        参数:
            base64_str: 图片的Base64编码字符串
            
        返回:
            按匹配索引排序的中心点坐标列表，每个坐标为[x, y]
        """
        # 解码图像
        img = cls._decode_base64_image(base64_str)
        
        # 检测目标
        valid_boxes = cls._detect_objects(img)
        if not valid_boxes:
            return []
            
        # 分割并排序边界框
        up_img, down_img = cls._split_and_sort_boxes(valid_boxes)
        
        # 提取区域
        up_regions = cls._extract_regions(img, up_img)
        down_regions = cls._extract_regions(img, down_img)
        
        # 匹配区域
        matches = cls._match_regions(up_regions, down_regions)
        
        # 保存图片切片
        cls._save_image_slices(img, up_regions, matches)
        
        # 计算中心点并返回
        return [
            [box[0] + box[2] / 2, box[1] + box[3] / 2]
            for box, _ in matches
        ]
    