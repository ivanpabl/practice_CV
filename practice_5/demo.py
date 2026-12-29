"""CPU-демо П5: JSONL и PNG, без GUI/HTTP; необязательные реальные веса."""

import json
import os
from pathlib import Path

import cv2

from src import analysis, scene
from src.model import load


def main():
    detector = load()
    destination = Path(os.getenv("CV_P5_OUTPUT", "demo_output"))
    destination.mkdir(parents=True, exist_ok=True)
    image_path = os.getenv("CV_P5_IMAGE")
    if image_path:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Не удалось прочитать {image_path}")
        frames = [image]
        sources = [None]
    else:
        frames = scene.frames()
        sources = scene.SOURCE_FRAMES
    with (destination / "events.jsonl").open("w", encoding="utf-8") as output:
        for index, (frame, source) in enumerate(zip(frames, sources)):
            detections = analysis.analyze(frame, source, detector)
            event = {"camera_id": "demo", "sequence": index, "result": detections}
            if source is not None:
                event["source_frame"] = source
            if not image_path and scene.TIMESTAMPS_MS[index] is not None:
                event["timestamp_ms"] = scene.TIMESTAMPS_MS[index]
            output.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            preview = frame.copy()
            for item in detections:
                x1, y1, x2, y2 = (round(value) for value in item["box"])
                cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if not cv2.imwrite(str(destination / f"frame_{index:02}.png"), preview):
                raise OSError("Не удалось сохранить PNG")


if __name__ == "__main__":
    main()