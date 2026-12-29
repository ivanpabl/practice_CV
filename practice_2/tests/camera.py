"""Конечная локальная камера: python -m tests.camera."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event
from time import sleep

import cv2

from src.scene import stream_frames as frames

META = [{'source_frame': 40, 'timestamp_ms': 0}, {'source_frame': 43}, {'timestamp_ms': 120}]
END = b'--frame--\r\n'


def part(index, jpeg):
    headers = f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\nX-Frame-Index: {index}\r\n'
    for key, value in META[index].items():
        headers += f'X-{key.title().replace("_", "-")}: {value}\r\n'
    return (headers + '\r\n').encode() + jpeg + b'\r\n'


class Camera(ThreadingHTTPServer):
    def __init__(self, port=0, mode='demo'):
        self.mode = mode
        self.resume = Event()
        self.closed = Event()
        self.jpegs = [cv2.imencode('.jpg', frame)[1].tobytes() for frame in frames()]
        self.paths = []
        super().__init__(('127.0.0.1', port), Feed)


class Feed(BaseHTTPRequestHandler):
    def do_GET(self):
        camera = self.server
        assert isinstance(camera, Camera)
        if self.path == '/ready':
            self.send_response(200)
            self.end_headers()
            return
        camera.paths.append(self.path)
        if camera.mode == 'offline':
            self.send_error(503)
            return
        first, second, third = [part(i, data) for i, data in enumerate(camera.jpegs)]
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        try:
            # Режем заголовок и тело, следующие две части отправляем вместе.
            for chunk in (first[:18], first[18:-30], first[-30:]):
                self.wfile.write(chunk)
                sleep(0.02)
            if camera.mode == 'gate' and not camera.resume.wait(12):
                return
            if camera.mode == 'hold':
                self.connection.settimeout(8)
                if not self.connection.recv(1):
                    camera.closed.set()
                return
            if camera.mode == 'cut':
                self.wfile.write(second[:-40])
            elif camera.mode == 'bad':
                self.wfile.write(part(1, b'not a jpeg') + END)
            else:
                self.wfile.write(second + third + END)
        except (BrokenPipeError, ConnectionResetError):
            camera.closed.set()


if __name__ == '__main__':
    with Camera(8010) as camera:
        camera.serve_forever()
