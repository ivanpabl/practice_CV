"""Локальные кадры и рамки П4; не зависит от решений прежних работ."""

import numpy as np

BOXES: dict[int | None, list[list[int]]] = {
    40: [[2, 3, 38, 43], [41, 12, 75, 66]],
    43: [],
    None: [[18, 20, 67, 70]],
}
SOURCE_FRAMES = (40, 43, None)
TIMESTAMPS_MS = (0, None, 120)


def boxes_for(source_frame: int | None) -> list[list[int]]:
    """Рамки этого кадра; None — отдельная запись без номера источника."""
    return [box.copy() for box in BOXES.get(source_frame, [])]


def frames() -> list[np.ndarray]:
    """Три цветных кадра BGR uint8 80×96; JPEG/HTTP здесь не нужны."""
    result: list[np.ndarray] = []
    for color in ((30, 90, 210), (15, 15, 15), (200, 70, 25)):
        frame = np.empty((80, 96, 3), dtype=np.uint8)
        frame[:] = color
        frame[20:45, 24:60] = (210, 35, 80)
        result.append(frame)
    return result