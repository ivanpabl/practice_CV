"""Три локальных кадра с различимыми даже после JPEG цветами фона."""

import numpy as np

SOURCE_FRAMES = (40, 43, None)
TIMESTAMPS_MS = (0, None, 120)
INTERESTING_CLASSES = frozenset({"bus", "car", "truck"})
THRESHOLD = 0.25


def frames() -> list[np.ndarray]:
    result: list[np.ndarray] = []
    for marker, color in ((10, (40, 100, 200)), (20, (12, 12, 12)), (30, (160, 90, 30))):
        frame = np.empty((80, 96, 3), dtype=np.uint8)
        frame[:] = color
        frame[0, 0] = (marker, 0, 0)
        result.append(frame)
    return result