"""
detector.py
-----------
Wraps the YOLOv8 model behind a simple, framework-agnostic interface:

    detector = PedestrianDetector()
    detections = detector.detect(frame)

The rest of the codebase works only with the `Detection` dataclass and
never touches Ultralytics' internal result objects directly. This makes
it easy to swap models later (e.g. YOLOv8s for accuracy, or a custom
fine-tuned pedestrian model) without changing main.py or utils.py.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from ultralytics import YOLO

import config


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int
    label: str


class PedestrianDetector:
    def __init__(
        self,
        model_path: str = config.MODEL_PATH,
        conf_threshold: float = config.CONFIDENCE_THRESHOLD,
        iou_threshold: float = config.IOU_THRESHOLD,
        target_classes: Optional[List[int]] = None,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes or config.TARGET_CLASSES
        self.class_names = self.model.names  # dict: class_id -> class name

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run YOLOv8 inference on a single BGR frame and return pedestrian detections."""
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.target_classes,
            imgsz=config.INFERENCE_IMG_SIZE,
            verbose=False,
        )

        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = self.class_names.get(cls_id, str(cls_id))

            detections.append(
                Detection(
                    x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                    confidence=conf, class_id=cls_id, label=label,
                )
            )

        return detections
