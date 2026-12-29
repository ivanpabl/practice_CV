"""Группа: порядок рамок, BGR→RGB, размер и нормализация."""

import cv2
import numpy as np

from src import analysis, scene


class Capture:
    labels = ("bus", "car", "truck")

    def __init__(self):
        self.calls = []

    def __call__(self, batch):
        self.calls.append(batch.copy())
        return np.zeros((len(batch), 3), dtype=np.float32)


def test_two_different_crops_are_batched_once(monkeypatch):
    frame = np.zeros((80, 96, 3), dtype=np.uint8)
    frame[0:17, 0:27] = (0, 0, 255)  # красный BGR
    frame[24:74, 30:40] = (255, 0, 0)  # синий BGR
    monkeypatch.setattr(scene, "boxes_for", lambda _: [[0, 0, 27, 17], [30, 24, 40, 74]])
    # Допускается импорт функции напрямую или через модуль scene.
    monkeypatch.setattr(analysis, "boxes_for", scene.boxes_for, raising=False)
    model = Capture()
    analysis.analyze(frame, 40, model)
    assert len(model.calls) == 1
    batch = model.calls[0]
    assert batch.shape == (2, 3, 224, 224)
    assert batch.dtype == np.float32
    np.testing.assert_allclose(batch[0, :, 112, 112],
                               [(1 - .485) / .229, - .456 / .224, - .406 / .225], atol=1e-5)
    np.testing.assert_allclose(batch[1, :, 112, 112],
                               [- .485 / .229, - .456 / .224, (1 - .406) / .225], atol=1e-5)


def test_current_frame_and_none_metadata(monkeypatch):
    monkeypatch.setattr(scene, "boxes_for", lambda _: [[0, 0, 20, 20]])
    monkeypatch.setattr(analysis, "boxes_for", scene.boxes_for, raising=False)
    model = Capture()
    dark = np.zeros((80, 96, 3), np.uint8)
    bright = np.full_like(dark, 255)
    analysis.analyze(dark, None, model)
    analysis.analyze(bright, None, model)
    assert len(model.calls) == 2
    assert not np.array_equal(model.calls[0], model.calls[1])


def test_scene_contract_and_empty_batch():
    frames = scene.frames()
    assert len(frames) == 3
    assert all(frame.shape == (80, 96, 3) and frame.dtype == np.uint8 for frame in frames)
    assert list(scene.SOURCE_FRAMES) == [40, 43, None]
    assert list(scene.TIMESTAMPS_MS) == [0, None, 120]
    model = Capture()
    assert analysis.analyze(frames[1], 43, model) == []
    assert model.calls == []
    assert len(scene.boxes_for(None)) == 1


def test_resize_then_center_crop_not_distort():
    frame = np.zeros((80, 96, 3), np.uint8)
    frame[5:25, 10:70] = (255, 0, 0)
    frame[5:25, 34:46] = (0, 0, 255)
    actual = analysis.prepare_crop(frame, [10, 5, 70, 25])
    assert actual.shape == (3, 224, 224)
    # 20×60 -> 256×768, центральные столбцы 272:496.
    rgb = cv2.cvtColor(frame[5:25, 10:70], cv2.COLOR_BGR2RGB)
    expected = cv2.resize(rgb, (768, 256), interpolation=cv2.INTER_LINEAR)[16:240, 272:496]
    expected = expected.transpose(2, 0, 1).astype(np.float32) / 255
    mean = np.array([.485, .456, .406], np.float32)[:, None, None]
    std = np.array([.229, .224, .225], np.float32)[:, None, None]
    np.testing.assert_allclose(actual, (expected - mean) / std, atol=1e-5)