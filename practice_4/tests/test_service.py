import pytest

from src.analysis import analyze
from src.model import load
from tests.bench import decode, record, request, stand
from tests.camera import META


def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            compare(actual[key], value)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            compare(left, right)
    elif isinstance(expected, float):
        assert not isinstance(actual, bool)
        assert actual == pytest.approx(expected, abs=1e-5)
    else:
        assert type(actual) is type(expected) and actual == expected


def test_live_analysis():
    model = load()
    with stand('gate', isolated=False) as (camera, port), request(port) as response:
        results = []
        for i, data in enumerate(camera.jpegs):
            result = record(response, i)
            expected = analyze(decode(data), META[i].get('source_frame'), model)
            compare(result, expected)
            results.append(result)
            camera.resume.set()
        assert response.read(1) == b''
        assert results[0] != results[2]
        assert results[1] == []
