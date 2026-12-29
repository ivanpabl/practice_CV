"""CPU-демо П4: без весов синтетическая сцена; с весами — снимок автобуса."""

import json
import os

import cv2

from src import analysis, scene
from src.model import load


def main():
    classifier = load()
    image_path = os.getenv("CV_P4_IMAGE")
    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Не удалось прочитать {image_path}")
        boxes = [[0, 0, frame.shape[1], frame.shape[0]],
                 [0, 625, 768, 965], [40, 828, 145, 933]]
        for box in boxes:
            item = analysis.best_answers(classifier(analysis.prepare_crop(frame, box)[None]), classifier.labels)[0]
            print(json.dumps({"box": box, "result": item}, ensure_ascii=False, allow_nan=False))
    else:
        for frame, source in zip(scene.frames(), scene.SOURCE_FRAMES):
            print(json.dumps({"source_frame": source,
                              "result": analysis.analyze(frame, source, classifier)},
                             ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()