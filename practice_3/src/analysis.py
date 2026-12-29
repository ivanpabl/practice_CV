import cv2
import numpy as np

from src import scene


def threshold_mask(
    frame: np.ndarray, roi: tuple[int, int, int, int], threshold: int
) -> np.ndarray:
    x1, y1, x2, y2 = roi
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return np.where(gray > threshold, 255, 0).astype(np.uint8)


def repair(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def regions(
    mask: np.ndarray, origin: tuple[int, int], min_area: int
) -> tuple[np.ndarray, list[dict]]:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask != 0).astype(np.uint8), connectivity=8
    )
    dx, dy = origin
    selected = np.zeros(mask.shape, dtype=np.uint8)
    objects = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        pixels_y, pixels_x = np.where(labels == label)
        selected[labels == label] = 255
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        objects.append({
            'area_px': area,
            'center': [float(pixels_x.mean() + dx), float(pixels_y.mean() + dy)],
            'box': [left + dx, top + dy, left + width + dx, top + height + dy],
        })
    objects.sort(key=lambda item: item['box'])
    return selected, objects


def analyze(
    frame: np.ndarray, source_frame: int | None, model: object = None
) -> dict:
    x1, y1, x2, y2 = scene.ROI
    mask = threshold_mask(frame, scene.ROI, scene.THRESHOLD)
    cleaned = repair(mask, scene.KERNEL_SIZE)
    _, objects = regions(cleaned, (x1, y1), scene.MIN_AREA)
    return {'count': len(objects), 'objects': objects}
