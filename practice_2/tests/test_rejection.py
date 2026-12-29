import cv2
import numpy as np
import pytest

from src import analysis, scene


def test_no_position_in_one_dimension_and_equal_roi():
    frame = scene.frames()[0]
    x1, y1, x2, y2 = scene.ROI
    width, height = x2 - x1, y2 - y1
    for size in ((height, width + 1), (height + 1, width)):
        pattern = np.arange(size[0] * size[1], dtype=np.uint32).reshape(size)
        assert analysis.best_match(frame, scene.ROI, pattern.astype(np.uint8)) is None
    equal = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    result = analysis.best_match(frame, scene.ROI, equal)
    assert result is not None
    assert result["box"] == [x1, y1, x2, y2]
    assert result["score"] == pytest.approx(1, abs=1e-5)


def test_flat_area_has_no_candidate():
    flat = np.full((80, 120, 3), 120, np.uint8)
    assert analysis.best_match(flat, scene.ROI, scene.template()) is None


def test_accept_preserves_score_and_includes_equality():
    candidate = {"box": [4, 7, 19, 18], "score": 0.8}
    assert analysis.accept(candidate.copy(), 0.8) == candidate
    assert analysis.accept(candidate.copy(), 0.7) == candidate
    assert analysis.accept({**candidate, "score": 0.799999}, 0.8) is None
    assert analysis.accept(None, 0.8) is None


def test_three_scenes_distinguish_absence_from_weak_match():
    first, empty, resized = scene.frames()
    assert all(f.shape == (80, 120, 3) and f.dtype == np.uint8 for f in (first, empty, resized))
    hit = analysis.analyze(first, 40)
    assert hit is not None and hit["box"] == [72, 39, 87, 50]
    assert analysis.analyze(empty, 43) is None
    assert analysis.analyze(resized, 44) is None
    candidate = analysis.best_match(empty, scene.ROI, scene.template())
    assert candidate is not None and candidate["score"] < scene.THRESHOLD - 0.1