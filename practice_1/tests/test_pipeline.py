import numpy as np

from src import analysis, scene


def test_scene_three_distinct_observations():
    first, empty, car = scene.frames()
    assert all(f.shape == (80, 104, 3) and f.dtype == np.uint8 for f in (first, empty, car))
    values = [analysis.analyze(f, n)["bright_fraction"] for n, f in enumerate((first, empty, car))]
    assert values[1] == 0.0
    assert 0 < values[0] < values[2] <= 1
    for jpeg in scene.jpeg_frames():
        decoded = analysis.decode(jpeg)
        gray = analysis.prepare(decoded, scene.ROI)
        expected = np.count_nonzero(analysis.binary_mask(gray, scene.THRESHOLD)) / gray.size
        assert analysis.analyze(decoded, None)["bright_fraction"] == expected
