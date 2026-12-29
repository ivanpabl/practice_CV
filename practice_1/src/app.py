import json
import os
from collections.abc import Iterator
from urllib.parse import quote

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from src.analysis import analyze, decode

app = FastAPI()


def _read_part(stream: Iterator[bytes]) -> Iterator[tuple[dict[str, str], bytes]]:
    buffer = bytearray()
    iterator = iter(stream)
    marker = b"--frame"

    while True:
        while marker not in buffer:
            try:
                buffer.extend(next(iterator))
            except StopIteration:
                return
        marker_index = buffer.find(marker)
        del buffer[: marker_index + len(marker)]

        while b"\r\n\r\n" not in buffer and b"\n\n" not in buffer:
            try:
                buffer.extend(next(iterator))
            except StopIteration:
                return

        separator = b"\r\n\r\n" if b"\r\n\r\n" in buffer else b"\n\n"
        header_end = buffer.find(separator)
        header_bytes = bytes(buffer[:header_end])
        del buffer[: header_end + len(separator)]

        if header_bytes.startswith(b"--"):
            return

        headers = {}
        for line in header_bytes.splitlines():
            if b":" in line:
                key, value = line.split(b":", 1)
                headers[key.decode("latin-1").strip().lower()] = value.decode("latin-1").strip()

        try:
            content_length = int(headers["content-length"])
        except (KeyError, ValueError):
            return

        while len(buffer) < content_length:
            try:
                buffer.extend(next(iterator))
            except StopIteration:
                return

        jpeg = bytes(buffer[:content_length])
        del buffer[:content_length]
        yield headers, jpeg


@app.get("/v1/cameras/{camera_id}/events")
def camera_events(camera_id: str):
    base_url = os.getenv("CAMERA_BASE_URL")
    if not base_url:
        raise HTTPException(status_code=503, detail="CAMERA_BASE_URL is not configured")
    base_url = base_url.rstrip("/")
    stream_url = f"{base_url}/v1/cameras/{quote(camera_id, safe='')}/stream"

    def events():
        with httpx.stream("GET", stream_url, timeout=None) as response:
            response.raise_for_status()
            sequence = 0
            for headers, jpeg in _read_part(response.iter_raw()):
                source_frame = int(headers["x-source-frame"]) if "x-source-frame" in headers else None
                event = {
                    "sequence": sequence,
                    "camera_id": camera_id,
                    "result": analyze(decode(jpeg), source_frame, model=None),
                }
                if source_frame is not None:
                    event["source_frame"] = source_frame
                if "x-timestamp-ms" in headers:
                    event["timestamp_ms"] = int(headers["x-timestamp-ms"])
                yield (json.dumps(event, allow_nan=False) + "\n").encode("utf-8")
                sequence += 1

    return StreamingResponse(events(), media_type="application/x-ndjson")
