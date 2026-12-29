"""Небольшие воспроизводимые BGR-сцены дороги; без JPEG и сети."""

import cv2
import numpy as np

ROI = (17, 13, 81, 61)
THRESHOLD = 170


def frames() -> list[np.ndarray]:
    """Свет, полностью тёмная ROI, белая машина поверх разметки."""
    road = np.full((80, 104, 3), (58, 67, 73), dtype=np.uint8)
    road[22:52, 30:36] = (231, 235, 239)
    road[22:52, 55:61] = (231, 235, 239)
    road[2:10, 2:20] = (255, 255, 255)  # вне ROI
    shadow = road.copy()
    x1, y1, x2, y2 = ROI
    shadow[y1:y2, x1:x2] = (25, 30, 35)
    car = road.copy()
    car[27:50, 27:67] = (235, 238, 240)
    return [road, shadow, car]


def jpeg_frames() -> list[bytes]:
    """Сжатые кадры для локального испытания decode (не точный эталон маски)."""
    encoded = []
    for frame in frames():
        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError("Не удалось кодировать сцену")
        encoded.append(buffer.tobytes())
    return encoded