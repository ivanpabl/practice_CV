"""Адаптер детектора: post-NMS кандидаты уже в координатах исходного кадра."""

import os
from pathlib import Path

import numpy as np


class TestDetector:
    def predict(self, frame: np.ndarray) -> list[dict]:
        # Цвет внутри однородной области переживает JPEG; одиночный пиксель — нет.
        blue, _, red = (int(value) for value in frame[10, 10])
        if red > 140 and blue < 90:
            return [
                {"class": "bus", "score": 0.94, "box": [4.5, 19.25, 73.75, 62.5]},
                {"class": "person", "score": 0.99, "box": [75.0, 4.0, 93.0, 70.0]},
                {"class": "bus", "score": 0.25, "box": [1.0, 1.0, 20.0, 20.0]},
                {"class": "car", "score": 0.24, "box": [21.0, 2.0, 50.0, 38.0]},
                {"class": "car", "score": 0.96, "box": [52.0, 1.0, 72.5, 16.0]},
            ]
        if blue > 120 and red < 90:
            return [{"class": "truck", "score": 0.75, "box": [18.125, 9.5, 85.0, 69.75]}]
        return []


class YOLODetector:
    def __init__(self, weights_path: str) -> None:
        from ultralytics import YOLO  # ty: ignore[import-not-found] -- опциональная CPU-среда

        self.network = YOLO(weights_path)

    def predict(self, frame: np.ndarray) -> list[dict]:
        # Низкий предварительный порог сохраняет кандидатов около 0.25;
        # NMS и возврат в размеры исходного изображения выполняет Ultralytics.
        result = self.network.predict(
            frame, device="cpu", imgsz=640, conf=0.01, iou=0.7, verbose=False
        )[0]
        return [
            {
                "class": result.names[int(box.cls.item())],
                "score": float(box.conf.item()),
                "box": [float(value) for value in box.xyxy[0].tolist()],
            }
            for box in result.boxes
        ]


def load() -> TestDetector | YOLODetector:
    """По умолчанию синтетический адаптер; CV_P5_WEIGHTS включает CPU YOLO."""
    path = os.getenv("CV_P5_WEIGHTS")
    if path:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        return YOLODetector(path)
    return TestDetector()