import numpy as np

from src import analysis


def test_fraction_on_ready_mask():
    mask = np.zeros((6, 8), np.uint8)
    mask[:2, :6] = 255
    assert analysis.bright_fraction(mask) == 0.25
    assert analysis.bright_fraction(np.zeros_like(mask)) == 0.0
