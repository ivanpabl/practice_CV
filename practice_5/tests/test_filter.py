"""Группа: строгий порог, классы, порядок и дробные рамки."""

import json

import numpy as np

from src import analysis, scene


class Candidates:
    def __init__(self, candidates):
        self.candidates = candidates
        self.frames = []

    def predict(self, frame):
        self.frames.append(frame.copy())
        return self.candidates


def test_strict_threshold_class_order_and_coordinates():
    candidates = [
        {"class": "car", "score": .25, "box": [1.0, 1.0, 4.0, 4.0]},
        {"class": "bus", "score": .251, "box": [2.125, 3.5, 45.75, 60.125]},
        {"class": "person", "score": .99, "box": [0.0, 0.0, 96.0, 80.0]},
        {"class": "truck", "score": .8, "box": [50.5, 10.25, 90.0, 70.0]},
        {"class": "car", "score": .249, "box": [1.0, 1.0, 4.0, 4.0]},
        {"class": "car", "score": .65, "box": [8.75, 62.5, 40.125, 78.25]},
    ]
    detector = Candidates(candidates)
    frame = scene.frames()[0]
    result = analysis.analyze(frame, None, detector)
    assert result == [
        {"class": "bus", "score": .251, "box": [2.125, 3.5, 45.75, 60.125]},
        {"class": "truck", "score": .8, "box": [50.5, 10.25, 90.0, 70.0]},
        {"class": "car", "score": .65, "box": [8.75, 62.5, 40.125, 78.25]},
    ]
    assert np.array_equal(detector.frames[0], frame)
    json.dumps(result, allow_nan=False)


def test_empty_candidates_still_call_detector():
    detector = Candidates([])
    assert analysis.analyze(scene.frames()[1], 43, detector) == []
    assert len(detector.frames) == 1