import cv2
import numpy as np


def decode(jpeg: bytes):
    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('Не удалось декодировать JPEG')
    return frame
