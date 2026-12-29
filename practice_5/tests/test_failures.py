import pytest

from tests.bench import decode, probe, record, request, stand


def test_unavailable():
    with stand('offline') as (_, port), request(port, status=502):
        pass


@pytest.mark.parametrize('mode', ['bad', 'cut'])
def test_no_fictitious_frame(mode):
    with stand(mode) as (_, port), request(port) as response:
        record(response, 0)
        assert response.read(1) == b''


def test_disconnect():
    with stand('hold') as (camera, port):
        with request(port) as response:
            assert record(response, 0) == probe(decode(camera.jpegs[0]), 40, None)
        assert camera.closed.wait(4), 'Соединение с камерой осталось открытым'
