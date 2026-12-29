"""Предметная часть П1: реализуйте функции по API.md."""

import cv2
import numpy as np

from src import scene


def decode(jpeg: bytes) -> np.ndarray:
    """Декодировать JPEG как BGR uint8; ошибка данных — ValueError."""
    if not jpeg:
        raise ValueError("JPEG data is empty")
    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("Invalid JPEG data")
    return frame


def prepare(frame: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    """Вырезать ROI, преобразовать BGR в серый и сгладить 5 × 5."""
    x1, y1, x2, y2 = roi
    cropped = frame[y1:y2, x1:x2]
    if cropped.size == 0:
        raise ValueError("ROI is empty")
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def binary_mask(gray: np.ndarray, threshold: int) -> np.ndarray:
    """Маска 0/255: белые значения строго больше порога."""
    return np.where(gray > threshold, 255, 0).astype(gray.dtype)


def bright_fraction(mask: np.ndarray) -> float:
    """Доля ненулевых пикселей маски относительно её площади."""
    if mask.size == 0:
        raise ValueError("Mask is empty")
    return float(np.count_nonzero(mask) / mask.size)


def analyze(
    frame: np.ndarray, source_frame: int | None, model: object = None
) -> dict[str, float]:
    """Результат одного кадра; source_frame и model здесь не используются."""
    prepared = prepare(frame, scene.ROI)
    mask = binary_mask(prepared, scene.THRESHOLD)
    return {"bright_fraction": bright_fraction(mask)}
