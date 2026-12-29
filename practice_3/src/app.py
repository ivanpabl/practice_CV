import json
import os

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from src import analysis, codec

app = FastAPI()


async def camera_events(camera_id: str):
    base_url = os.environ['CAMERA_BASE_URL'].rstrip('/')
    url = f'{base_url}/v1/cameras/{camera_id}/stream'
    sequence = 0
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream('GET', url) as response:
            response.raise_for_status()
            buffer = bytearray()
            async for chunk in response.aiter_bytes():
                buffer.extend(chunk)
                while True:
                    marker = buffer.find(b'--frame')
                    if marker < 0:
                        break
                    if marker:
                        del buffer[:marker]
                    boundary_end = buffer.find(b'\r\n', len(b'--frame'))
                    if boundary_end < 0:
                        break
                    if buffer.startswith(b'--frame--'):
                        return
                    header_end = buffer.find(b'\r\n\r\n', boundary_end)
                    if header_end < 0:
                        break
                    headers = {}
                    for line in bytes(buffer[boundary_end + 2:header_end]).split(b'\r\n'):
                        if b':' in line:
                            key, value = line.split(b':', 1)
                            headers[key.strip().lower()] = value.strip()
                    try:
                        length = int(headers[b'content-length'])
                    except (KeyError, ValueError):
                        del buffer[:header_end + 4]
                        continue
                    payload_start = header_end + 4
                    payload_end = payload_start + length
                    if len(buffer) < payload_end:
                        break
                    jpeg = bytes(buffer[payload_start:payload_end])
                    del buffer[:payload_end]
                    frame = codec.decode(jpeg)
                    source_frame = int(headers[b'x-source-frame']) if b'x-source-frame' in headers else None
                    event = {'sequence': sequence, 'camera_id': camera_id}
                    if b'x-source-frame' in headers:
                        event['source_frame'] = source_frame
                    if b'x-timestamp-ms' in headers:
                        event['timestamp_ms'] = int(headers[b'x-timestamp-ms'])
                    event['result'] = analysis.analyze(frame, source_frame, None)
                    yield (json.dumps(event, allow_nan=False) + '\n').encode('utf-8')
                    sequence += 1


@app.get('/v1/cameras/{camera_id}/events')
async def events(camera_id: str):
    return StreamingResponse(camera_events(camera_id), media_type='application/x-ndjson')
