import numpy as np
import pytest

from src import analysis, scene


def test_empty_diagonal_hole_edge_and_minimum_area():
    binary = np.zeros((12, 20), np.uint8)
    selected, objects = analysis.regions(binary.copy(), (10, 20), 6)
    assert objects == []
    np.testing.assert_array_equal(selected, binary, strict=True)
    binary[0:3, 0:2] = 255  # площадь ровно 6, край слева и сверху
    binary[5:10, 8:13] = 255
    binary[7, 10] = 0  # отверстие, площадь 24, центр остаётся целым
    binary[10, 13] = 255  # касание углом: компонент площадью 25
    expected = binary.copy()
    binary[2, 18] = 255  # малая область отбрасывается
    selected, objects = analysis.regions(binary, (10, 20), 6)
    np.testing.assert_array_equal(selected, expected, strict=True)
    assert len(objects) == 2
    assert objects[0] == {"area_px": 6, "center": [10.5, 21.0], "box": [10, 20, 12, 23]}
    assert objects[1]["area_px"] == 25
    assert objects[1]["box"] == [18, 25, 24, 31]
    assert objects[1]["center"] == pytest.approx([20.12, 27.12], abs=1e-9)
    assert np.count_nonzero(selected) == sum(obj["area_px"] for obj in objects)


def test_fractional_centroid_sorting_by_box_not_label():
    binary = np.zeros((12, 16), np.uint8)
    binary[7:9, 1:4] = 255
    binary[1:4, 10:12] = 255
    binary[3, 12] = 255  # центр отличается от центра рамки
    selected, objects = analysis.regions(binary.copy(), (3, 8), 6)
    np.testing.assert_array_equal(selected, binary, strict=True)
    assert [obj["box"] for obj in objects] == [[4, 15, 7, 17], [13, 9, 16, 12]]
    assert objects[1]["area_px"] == 7
    assert objects[1]["center"] == pytest.approx([13 + 5 / 7, 10 + 1 / 7], abs=1e-9)


def test_scene_full_pipeline_shape_and_count():
    first, empty, changed = scene.frames()
    result = analysis.analyze(first, 4)
    assert result["count"] == len(result["objects"]) == 3
    assert [o["area_px"] for o in result["objects"]] == [100, 154, 154]
    assert [o["box"] for o in result["objects"]] == [
        [30, 20, 35, 40], [45, 19, 52, 41], [56, 19, 63, 41]
    ]
    assert analysis.analyze(empty, 5) == {"count": 0, "objects": []}
    assert analysis.analyze(changed, 6)["objects"] != result["objects"]