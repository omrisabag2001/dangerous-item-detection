"""YOLO detection logic."""

from dataclasses import dataclass
from typing import List, Tuple

from ultralytics import YOLO


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: Tuple[float, float, float, float]


class YoloDetector:
    def __init__(self, model_path: str, confidence: float = 0.30):
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, image_path: str) -> List[Detection]:
        results = self.model(image_path, conf=self.confidence)
        result = results[0]

        detections: List[Detection] = []

        if result.boxes is None:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        for box, cls, conf in zip(boxes, classes, confs):
            class_id = int(cls)
            class_name = self.model.names.get(class_id, "unknown")
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(conf),
                    box=tuple(float(x) for x in box),
                )
            )

        return detections
