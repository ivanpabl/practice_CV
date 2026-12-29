import cv2
import numpy as np
import pytest

from src import analysis, scene


def test_gray_matching_nonsquare_template_last_position():
    rng = np.random.default_rng(42)
    patch = rng.integers(0, 256, (7, 11), dtype=np.uint8)
    frame = np.full((80, 120, 3), (25, 45, 65), np.uint8)
    roi = (17, 13, 64, 46)
    x2, y2 = roi[2:]
    frame[y2 - 7 : y2, x2 - 11 : x2] = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    frame[2:9, 3:14] = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    result = analysis.best_match(frame, roi, patch)
    assert result is not None
    assert result["box"] == [x2 - 11, y2 - 7, x2, y2]
    assert result["score"] == pytest.approx(1, abs=1e-5)


def test_only_roi_and_grayscale_not_bgr_channels():
    patch = scene.template()
    frame = scene.frames()[0]
    result = analysis.best_match(frame, scene.ROI, patch)
    assert result is not None
    assert result["box"] == [72, 39, 87, 50]
    assert result["score"] == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("covered_columns", [2, 6])
def test_best_match_keeps_partial_score_on_both_sides_of_threshold(covered_columns):
    frame = scene.frames()[0]
    patch = scene.template()
    frame[39:50, 72 : 72 + covered_columns] = (35, 140, 220)
    window = cv2.cvtColor(frame[39:50, 72:87], cv2.COLOR_BGR2GRAY)
    # TM_CCOEFF_NORMED в известном окне — корреляция Пирсона.
    expected = np.corrcoef(patch.ravel(), window.ravel())[0, 1]

    candidate = analysis.best_match(frame, scene.ROI, patch)
    assert candidate is not None
    assert candidate["box"] == [72, 39, 87, 50]
    assert candidate["score"] == pytest.approx(expected, abs=1e-5)