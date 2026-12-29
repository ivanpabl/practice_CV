"""Группа: подменяемый адаптер без импорта тяжёлых моделей."""

import cv2
import numpy as np

from src import analysis, scene
from src.model import load


def test_scene_contract_and_default_adapter(monkeypatch):
    monkeypatch.delenv("CV_P5_WEIGHTS", raising=False)
    frames = scene.frames()
    assert len(frames) == 3
    assert all(f.shape == (80, 96, 3) and f.dtype == np.uint8 for f in frames)
    assert list(scene.SOURCE_FRAMES) == [40, 43, None]
    assert list(scene.TIMESTAMPS_MS) == [0, None, 120]
    detector = load()
    assert [len(detector.predict(f)) for f in frames] == [5, 0, 1]
    assert analysis.analyze(frames[1], 43, detector) == []


def test_current_frame_not_stale(monkeypatch):
    monkeypatch.delenv("CV_P5_WEIGHTS", raising=False)
    detector = load()
    results = [analysis.analyze(frame, source, detector)
               for frame, source in zip(scene.frames(), scene.SOURCE_FRAMES)]
    assert results == [
        [
            {"class": "bus", "score": 0.94, "box": [4.5, 19.25, 73.75, 62.5]},
            {"class": "car", "score": 0.96, "box": [52.0, 1.0, 72.5, 16.0]},
        ],
        [],
        [{"class": "truck", "score": 0.75, "box": [18.125, 9.5, 85.0, 69.75]}],
    ]


def test_adapter_after_jpeg_roundtrip():
    detector = load()
    decoded = [cv2.imdecode(cv2.imencode(".jpg", frame)[1], cv2.IMREAD_COLOR)
               for frame in scene.frames()]
    counts = []
    for frame in decoded:
        assert frame is not None
        counts.append(len(detector.predict(frame)))
    assert counts == [5, 0, 1]