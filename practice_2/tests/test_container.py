"""Проверка П2 на конечной записи преподавательской камеры."""
import os
from time import monotonic, sleep

import httpx
import pytest

from tests.bench import application, decode, probe, record, request


def reference(base):
    with httpx.Client(base_url=base, timeout=3, trust_env=False) as client:
        ready = client.get('/ready').raise_for_status().json()
        if not (ready['ready'] and ready['mode'] == 'test' and ready['version'] == '1.0.0'
                and ready['dataset_id'] == 'demo'):
            raise RuntimeError(f'Неверная конфигурация камеры: {ready}')
        path = '/v1/cameras/road'
        count = client.get(path + '/info').raise_for_status().json()['frame_count']
        assert count == 12, 'Ожидалась запись road из 12 кадров'
        expected = []
        for index in range(count):
            image = client.get(f'{path}/frame/{index}').raise_for_status()
            metadata = {
                'source_frame': int(image.headers['X-Source-Frame']),
                'timestamp_ms': int(image.headers['X-Timestamp-Ms']),
            }
            frame = decode(image.content)
            checksum = probe(frame, metadata['source_frame'], None)
            expected.append((metadata, checksum))
        return expected


@pytest.mark.parametrize('isolated', [True, False], ids=['pixels', 'analysis'])
@pytest.mark.timeout(45)
def test_camera_service(isolated):
    base = os.environ.get('CAMERA_BASE_URL')
    if not base:
        if os.environ.get('CI'):
            pytest.fail('В CI необходим CAMERA_BASE_URL')
        pytest.skip('Для сквозной проверки укажите CAMERA_BASE_URL камеры')
    expected = reference(base)
    with application(base, isolated=isolated) as port, request(port, 'road') as response:
        for index, (metadata, checksum) in enumerate(expected):
            result = record(response, index, 'road', metadata)
            if isolated:
                assert result == checksum, f'Неверные пиксели кадра {index}'
            else:
                assert result is None, f'Неверный результат кадра {index}'
        assert response.read(1) == b'', 'Лишние записи после конца потока'


if __name__ == '__main__':
    deadline = monotonic() + 30
    while True:
        try:
            frames = reference(os.environ['CAMERA_BASE_URL'])
            print(f'Камера road готова: {len(frames)} кадров')
            break
        except httpx.HTTPError as exc:
            if monotonic() >= deadline:
                raise SystemExit(f'Ошибка стенда камеры: {exc}') from exc
            sleep(1)