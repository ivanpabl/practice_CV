import json
import logging
import os

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from src import analysis, codec, model

app = FastAPI()
logger = logging.getLogger(__name__)


async def read_events(response, camera_id):
    buffer = bytearray()
    sequence = 0
    loaded_model = model.load()
    try:
        async for chunk in response.aiter_bytes():
            buffer.extend(chunk)
            while True:
                start = buffer.find(b'--frame')
                if start < 0:
                    if len(buffer) > 7:
                        del buffer[:-7]
                    break
                if start:
                    del buffer[:start]
                if buffer.startswith(b'--frame--'):
                    return
                line_end = buffer.find(b'\r\n')
                if line_end < 0:
                    break
                header_end = buffer.find(b'\r\n\r\n', line_end)
                if header_end < 0:
                    break
                headers = {}
                try:
                    for line in bytes(buffer[line_end + 2:header_end]).decode('ascii').split('\r\n'):
                        name, value = line.split(':', 1)
                        headers[name.strip().lower()] = value.strip()
                    length = int(headers['content-length'])
                    if length < 0:
                        raise ValueError('negative Content-Length')
                except (UnicodeDecodeError, ValueError, KeyError) as exc:
                    logger.warning('Invalid MJPEG frame headers for camera %s: %s', camera_id, exc)
                    return
                body_start = header_end + 4
                body_end = body_start + length
                if len(buffer) < body_end:
                    break
                jpeg = bytes(buffer[body_start:body_end])
                del buffer[:body_end]
                if buffer.startswith(b'\r\n'):
                    del buffer[:2]
                try:
                    frame = codec.decode(jpeg)
                except Exception as exc:
                    logger.warning('JPEG decoding failed for camera %s: %s', camera_id, exc)
                    return
                event = {'camera_id': camera_id, 'sequence': sequence}
                try:
                    source_frame = int(headers['x-source-frame'])
                    event['source_frame'] = source_frame
                except (KeyError, ValueError):
                    source_frame = None
                try:
                    event['timestamp_ms'] = int(headers['x-timestamp-ms'])
                except (KeyError, ValueError):
                    pass
                try:
                    result = analysis.analyze(frame, source_frame, loaded_model)
                    event['result'] = result
                    yield (json.dumps(event, allow_nan=False) + '\n').encode()
                except Exception as exc:
                    logger.warning('Frame analysis failed for camera %s: %s', camera_id, exc)
                    return
                sequence += 1
        if buffer and not buffer.startswith(b'--frame--'):
            logger.warning('MJPEG stream ended with an incomplete frame for camera %s', camera_id)
    finally:
        await response.aclose()


@app.get('/v1/cameras/{camera_id}/events')
async def camera_events(camera_id: str):
    base_url = os.environ.get('CAMERA_BASE_URL')
    if not base_url:
        raise HTTPException(status_code=502, detail='Camera service is unavailable')
    client = httpx.AsyncClient(timeout=None)
    request = client.build_request('GET', f"{base_url.rstrip('/')}/v1/cameras/{camera_id}/stream")
    try:
        response = await client.send(request, stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise HTTPException(status_code=502, detail='Camera service is unavailable') from exc
    if response.status_code < 200 or response.status_code >= 300:
        await response.aclose()
        await client.aclose()
        raise HTTPException(status_code=502, detail='Camera service is unavailable')

    async def stream():
        try:
            async for record in read_events(response, camera_id):
                yield record
        finally:
            await response.aclose()
            await client.aclose()

    return StreamingResponse(stream(), media_type='application/x-ndjson')
