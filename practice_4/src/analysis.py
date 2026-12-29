import cv2
import numpy as np

from . import scene


def prepare_crop(frame: np.ndarray, box: list[int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    height, width = crop.shape[:2]
    scale = 256 / min(height, width)
    resized_width = int(np.floor(width * scale + 0.5))
    resized_height = int(np.floor(height * scale + 0.5))
    resized = cv2.resize(crop, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    left = (resized_width - 224) // 2
    top = (resized_height - 224) // 2
    chw = resized[top:top + 224, left:left + 224].transpose(2, 0, 1).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return (chw - mean) / std


def best_answers(logits: np.ndarray, labels: tuple[str, ...] | list[str]) -> list[dict[str, str | float]]:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(labels) or values.shape[1] == 0:
        raise ValueError("logits must have shape (N, len(labels))")
    shifted = values - np.max(values, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
    winners = np.argmax(probabilities, axis=1)
    return [{"class": labels[index], "score": float(probabilities[row, index])}
            for row, index in enumerate(winners)]


def analyze(frame: np.ndarray, source_frame: int | None, model: object) -> list[dict[str, str | float]]:
    boxes = scene.boxes_for(source_frame)
    if not boxes:
        return []
    batch = np.stack([prepare_crop(frame, box) for box in boxes]).astype(np.float32, copy=False)
    return best_answers(model(batch), model.labels)
