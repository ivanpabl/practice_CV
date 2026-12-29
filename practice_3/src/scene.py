"""Синтетический переход и точная контрольная маска в памяти."""

import numpy as np

ROI = (24, 14, 72, 46)
THRESHOLD = 170
KERNEL_SIZE = 3
MIN_AREA = 5


def reference_mask() -> np.ndarray:
    """Три раздельные сплошные полосы внутри ROI (до дефектов)."""
    mask = np.zeros((32, 48), np.uint8)
    mask[6:26, 6:11] = 255
    mask[5:27, 21:28] = 255
    mask[5:27, 32:39] = 255
    return mask


def frames() -> list[np.ndarray]:
    """Переход с дефектами, пустой переход, иная конфигурация полос."""
    frame = np.full((80, 120, 3), (52, 61, 65), np.uint8)
    frame[1:10, 1:15] = (255, 255, 255)  # вне ROI
    x1, y1, x2, y2 = ROI
    mask = reference_mask()
    mask[15, 6:11] = 0  # поперечный разрыв
    mask[16, 28:32] = 255  # тонкая горизонтальная перемычка
    mask[2, 14] = 255
    mask[29:31, 43:45] = 255
    frame[y1:y2, x1:x2][mask != 0] = (240, 240, 240)
    empty = frame.copy()
    empty[y1:y2, x1:x2] = (52, 61, 65)
    shifted = empty.copy()
    shifted[21:41, 35:41] = (240, 240, 240)
    return [frame, empty, shifted]