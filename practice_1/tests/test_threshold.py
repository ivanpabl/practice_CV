import numpy as np
import pytest

from src import analysis


@pytest.mark.parametrize("threshold", [0, 64, 170, 255])
def test_strict_binary_threshold(threshold: int) -> None:
    gray = np.array([[169, 170, 171, 0, 1], [63, 64, 65, 254, 255]], np.uint8)
    expected = np.where(gray > threshold, 255, 0).astype(np.uint8)

    mask = analysis.binary_mask(gray, threshold)
    assert mask.dtype == expected.dtype
    assert mask.shape == expected.shape
    np.testing.assert_array_equal(mask, expected)


def test_isolated_spot_after_smoothing() -> None:
    point = np.full((9, 9, 3), 50, np.uint8)
    point[4, 4] = 255
    prepared = analysis.prepare(point, (0, 0, 9, 9))
    assert analysis.binary_mask(prepared, 170)[4, 4] == 0
