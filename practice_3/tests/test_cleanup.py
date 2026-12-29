import cv2
import numpy as np

from src import analysis, scene


def test_threshold_without_blur_and_outside_roi():
    frame = np.full((80, 120, 3), 30, np.uint8)
    frame[0:7, 0:7] = 255
    roi = (13, 9, 43, 29)
    frame[11:14, 16:19] = (0, 0, 255)  # BGR красный: серый около 76
    frame[16:19, 23:26] = 170
    frame[19:22, 32:35] = 171
    actual = analysis.threshold_mask(frame, roi, 170)
    expected = np.zeros((20, 30), np.uint8)
    expected[10:13, 19:22] = 255
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, expected)


def test_open_then_close_known_defects_and_border():
    raw = np.zeros((17, 29), np.uint8)
    raw[3:14, 3:8] = 255
    raw[8, 3:8] = 0  # закрытие восстанавливает один ряд
    raw[3:14, 14:19] = 255
    raw[3:14, 22:27] = 255
    raw[7, 19:22] = 255  # открытие разрывает мост
    raw[1, 10] = 255
    expected = np.zeros_like(raw)
    expected[3:14, 3:8] = 255
    expected[3:14, 14:19] = 255
    expected[3:14, 22:27] = 255
    np.testing.assert_array_equal(analysis.repair(raw, 3), expected)
    edge = np.zeros((8, 11), np.uint8)
    edge[1:7, :2] = 255
    edge[5:8, 8:11] = 255
    kernel = np.ones((3, 3), np.uint8)
    expected_edge = cv2.morphologyEx(
        cv2.morphologyEx(edge, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel
    )
    np.testing.assert_array_equal(analysis.repair(edge, 3), expected_edge)


def test_scene_exact_mask_shape_not_just_count():
    first, empty, changed = scene.frames()
    assert all(f.shape == (80, 120, 3) and f.dtype == np.uint8 for f in (first, empty, changed))
    raw = analysis.threshold_mask(first, scene.ROI, scene.THRESHOLD)
    np.testing.assert_array_equal(analysis.repair(raw, scene.KERNEL_SIZE), scene.reference_mask())
    assert np.count_nonzero(analysis.threshold_mask(empty, scene.ROI, scene.THRESHOLD)) == 0