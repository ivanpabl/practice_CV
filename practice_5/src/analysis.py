import numpy as np

from src import scene


def analyze(frame: np.ndarray, source_frame: int | None, model: object) -> list[dict]:
    candidates = model.predict(frame)
    return [
        {"class": candidate["class"], "score": candidate["score"], "box": candidate["box"]}
        for candidate in candidates
        if candidate["class"] in scene.INTERESTING_CLASSES
        and candidate["score"] > scene.THRESHOLD
    ]
