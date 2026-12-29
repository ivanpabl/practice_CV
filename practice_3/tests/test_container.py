"""Проверка П3 на конечной записи преподавательской камеры."""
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
        path = '/v1/cameras/shapes'
        count = client.get(path + '/info').raise_for_status().json()['frame_count']
        assert count == 3, 'Ожидалась запись shapes из 3 кадров'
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


def expected_result(index):
    # Контрольные измерения для трёх кадров shapes в координатах полного кадра.
    if index == 0:
        return {'count': 0, 'objects': []}
    if index == 1:
        obj = {'area_px': 720, 'center': [47.5, 36.5], 'box': [28, 28, 68, 46]}
    else:
        obj = {'area_px': 792, 'center': [49.5, 36.5], 'box': [28, 28, 72, 46]}
    return {'count': 1, 'objects': [obj]}


@pytest.mark.parametrize('isolated', [True, False], ids=['pixels', 'analysis'])
@pytest.mark.timeout(45)
def test_camera_service(isolated):
    base = os.environ.get('CAMERA_BASE_URL')
    if not base:
        if os.environ.get('CI'):
            pytest.fail('В CI необходим CAMERA_BASE_URL')
        pytest.skip('Для сквозной проверки укажите CAMERA_BASE_URL камеры')
    expected = reference(base)
    with application(base, isolated=isolated) as port, request(port, 'shapes') as response:
        for index, (metadata, checksum) in enumerate(expected):
            result = record(response, index, 'shapes', metadata)
            if isolated:
                assert result == checksum, f'Неверные пиксели кадра {index}'
            else:
                assert result == expected_result(index), f'Неверный результат кадра {index}'
        assert response.read(1) == b'', 'Лишние записи после конца потока'


if __name__ == '__main__':
    deadline = monotonic() + 30
    while True:
        try:
            frames = reference(os.environ['CAMERA_BASE_URL'])
            print(f'Камера shapes готова: {len(frames)} кадров')
            break
        except httpx.HTTPError as exc:
            if monotonic() >= deadline:
                raise SystemExit(f'Ошибка стенда камеры: {exc}') from exc
            sleep(1)