import cv2
import numpy as np
import pytest

from src import analysis, scene


def test_decode_bgr_and_invalid_data():
    image = np.zeros((80, 104, 3), np.uint8)
    image[:, :52] = (240, 30, 10)
    image[:, 52:] = (10, 30, 240)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 100])
    assert ok
    actual = analysis.decode(encoded.tobytes())
    assert actual.shape == image.shape and actual.dtype == np.uint8
    assert actual[40, 25, 0] > actual[40, 25, 2]
    assert actual[40, 75, 2] > actual[40, 75, 0]
    for bad in (b"", b"not a jpeg", b"\xff\xd8\x00"):
        with pytest.raises(ValueError):
            analysis.decode(bad)


def test_crop_gray_then_blur():
    frame = scene.frames()[0].copy()
    roi = (13, 9, 79, 58)
    frame[10:15, 18:22] = (255, 0, 0)
    frame[30:35, 42:46] = (0, 0, 255)
    x1, y1, x2, y2 = roi
    expected = cv2.GaussianBlur(
        cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (5, 5), 0
    )
    actual = analysis.prepare(frame, roi)
    assert actual.shape == (y2 - y1, x2 - x1)
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, expected)