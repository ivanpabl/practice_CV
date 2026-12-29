"""Стенд на loopback. Приложение запускается в отдельном процессе."""
import json
import multiprocessing
import os
import socket
from contextlib import contextmanager
from http.client import HTTPConnection
from importlib import import_module
from importlib.util import find_spec
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI

from tests.camera import META, Camera


def probe(frame, source_frame, model):
    assert frame.dtype == np.uint8 and frame.ndim == 3
    return [frame.sum(axis=(0, 1)).tolist(), source_frame]


def serve(sock, base, isolated):
    os.environ['CAMERA_BASE_URL'] = base
    if isolated:
        analysis = import_module('src.analysis')
        patch.object(analysis, 'analyze', probe).start()
        if hasattr(analysis, 'decode'):
            patch.object(analysis, 'decode', decode).start()
    if find_spec('src.model'):
        module = import_module('src.model')
        original = module.load
        calls = 0

        def counted():
            nonlocal calls
            calls += 1
            assert calls <= 1, 'Повторная загрузка модели в одном подключении'
            return original()

        if not isolated:
            patch.object(module, 'load', counted).start()
    app = getattr(import_module('src.app'), 'app', None)
    if not isinstance(app, FastAPI):
        raise TypeError('Создайте app = FastAPI() в src/app.py')
    uvicorn.Server(uvicorn.Config(app, log_level='warning')).run(sockets=[sock])


def decode(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


@contextmanager
def stand(mode='demo', isolated=True):
    with Camera(mode=mode) as camera:
        thread = Thread(target=camera.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            check = HTTPConnection('127.0.0.1', camera.server_port, timeout=3)
            check.request('GET', '/ready')
            assert check.getresponse().status == 200, 'Не запустился эмулятор'
            check.close()
            base = f'http://127.0.0.1:{camera.server_port}'
            with application(base, isolated) as port:
                try:
                    yield camera, port
                finally:
                    camera.resume.set()
        finally:
            camera.shutdown()
            thread.join(1)


@contextmanager
def application(base, isolated=False):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        process = multiprocessing.get_context('spawn').Process(
            target=serve, args=(sock, base, isolated)
        )
        process.start()
        try:
            deadline = monotonic() + 10
            while process.is_alive() and monotonic() < deadline:
                try:
                    with socket.create_connection(sock.getsockname(), timeout=0.2):
                        break
                except OSError:
                    sleep(0.05)
            else:
                pytest.fail('Стенд готов, но src.app:app не запущено. Проверьте импорт и создание FastAPI.')
            yield sock.getsockname()[1]
        finally:
            process.terminate()
            process.join(1)
            if process.is_alive():
                process.kill()
                process.join(2)


@contextmanager
def request(port, name='east-7', status=200):
    client = HTTPConnection('127.0.0.1', port, timeout=4)
    try:
        client.request('GET', f'/v1/cameras/{name}/events')
        with client.getresponse() as response:
            assert response.status == status
            if status == 200:
                assert response.headers.get_content_type() == 'application/x-ndjson'
            yield response
    except TimeoutError:
        pytest.fail('Тайм-аут: отправьте строку сразу после JPEG, не дожидаясь конца видео')
    finally:
        client.close()


def record(response, index, name='east-7', metadata=None):
    raw = response.readline(65536)
    assert raw.endswith(b'\n'), 'Нет полной строки NDJSON'
    event = json.loads(raw.decode('utf-8'))
    json.dumps(event, allow_nan=False)
    result = event.pop('result')
    assert all(type(value) is int for key, value in event.items() if key != 'camera_id')
    if metadata is None:
        metadata = META[index]
    assert event == {'camera_id': name, 'sequence': index, **metadata}
    return result
