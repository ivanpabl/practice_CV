from tests.bench import decode, probe, record, request, stand
from tests.camera import META


def test_first_before_next_frame():
    with stand('gate') as (camera, port), request(port) as response:
        assert record(response, 0) == probe(decode(camera.jpegs[0]), 40, None)
        camera.resume.set()
        record(response, 1)
        record(response, 2)
        assert response.read(1) == b''


def test_order_and_new_connection():
    with stand() as (camera, port):
        for name in ['north', 'south']:
            with request(port, name) as response:
                for index, data in enumerate(camera.jpegs):
                    expected = probe(decode(data), META[index].get('source_frame'), None)
                    assert record(response, index, name) == expected
                assert response.read(1) == b''
        assert camera.paths == ['/v1/cameras/north/stream', '/v1/cameras/south/stream']
