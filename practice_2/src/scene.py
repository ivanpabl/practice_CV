"""Неоднородный образец знака и три контролируемых BGR-кадра."""

import cv2
import numpy as np

ROI = (21, 12, 103, 67)
THRESHOLD = 0.80


def template() -> np.ndarray:
    """Несимметричный серый образец 11 × 15 (высота × ширина)."""
    rng = np.random.default_rng(602)
    patch = rng.integers(25, 230, (11, 15), dtype=np.uint8)
    patch[2:9, 6:8] = 250
    patch[7:9, 3:12] = 12
    return patch


def frames() -> list[np.ndarray]:
    """Знак в ROI, пустая сцена, знак другого масштаба."""
    rng = np.random.default_rng(60)
    gray = rng.integers(35, 120, (80, 120), dtype=np.uint8)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    base[1:10, 1:19] = (255, 255, 255)  # яркое вне области поиска
    pattern = template()
    full = base.copy()
    full[39:50, 72:87] = cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)
    small = base.copy()
    reduced = cv2.resize(pattern, (9, 7), interpolation=cv2.INTER_AREA)
    small[39:46, 72:81] = cv2.cvtColor(reduced, cv2.COLOR_GRAY2BGR)
    return [full, base, small]


def stream_frames() -> list[np.ndarray]:
    """В потоке после исчезновения знак появляется в другом месте."""
    first, empty, _ = frames()
    last = empty.copy()
    last[18:29, 31:46] = cv2.cvtColor(template(), cv2.COLOR_GRAY2BGR)
    return [first, empty, last]