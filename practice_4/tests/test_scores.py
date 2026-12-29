"""Группа: softmax по строкам, ничья, порядок и JSON-совместимость."""

import json

import numpy as np
import pytest

from src import analysis, scene


class Fixed:
    labels = ("bus", "car", "truck")

    def __init__(self, logits):
        self.logits = np.asarray(logits, dtype=np.float64)

    def __call__(self, batch):
        assert len(batch) == len(self.logits)
        return self.logits


def test_per_row_probability_and_order():
    result = analysis.best_answers(np.array([[2, 1, 0], [0, 1, 2]]), Fixed.labels)
    assert [item["class"] for item in result] == ["bus", "truck"]
    assert [item["score"] for item in result] == pytest.approx([.6652409557748218] * 2, abs=1e-6)
    json.dumps(result, allow_nan=False)


def test_analyze_returns_predictions_in_box_order():
    # После softmax веса строк пропорциональны (1, 2, 1) и (1, 1, 6).
    model = Fixed(np.log([[1, 2, 1], [1, 1, 6]]))
    result = analysis.analyze(scene.frames()[0], 40, model)
    assert result == [
        {"class": "car", "score": pytest.approx(2 / 4, abs=1e-6)},
        {"class": "truck", "score": pytest.approx(6 / 8, abs=1e-6)},
    ]
    json.dumps(result, allow_nan=False)


def test_first_index_on_tie_and_stable_softmax():
    result = analysis.best_answers(np.array([[1001, 1001, 1000]]), Fixed.labels)
    assert result[0]["class"] == "bus"
    assert result[0]["score"] == pytest.approx(1 / (2 + np.exp(-1)), abs=1e-6)