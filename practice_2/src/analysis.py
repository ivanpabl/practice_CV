import cv2
import numpy as np

from src import scene


def best_match(
    frame: np.ndarray, roi: tuple[int, int, int, int], template: np.ndarray
) -> dict | None:
    x1, y1, x2, y2 = roi
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    height, width = template.shape
    if gray.std() == 0 or height > gray.shape[0] or width > gray.shape[1]:
        return None
    scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, location = cv2.minMaxLoc(scores)
    left, top = location
    return {
        'box': [x1 + left, y1 + top, x1 + left + width, y1 + top + height],
        'score': float(score),
    }


def accept(candidate: dict | None, threshold: float) -> dict | None:
    if candidate is None or candidate['score'] < threshold:
        return None
    return candidate


def analyze(
    frame: np.ndarray, source_frame: int | None, model: object = None
) -> dict | None:
    return accept(best_match(frame, scene.ROI, scene.template()), scene.THRESHOLD)
