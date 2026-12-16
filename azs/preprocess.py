"""A2. Предобработка кадра: приведение к квадрату 640×640 с сохранением пропорций (letterbox)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Letterbox:
    image: np.ndarray   # подготовленное изображение size×size, BGR
    scale: float        # во сколько раз уменьшен исходный кадр
    pad_x: int          # отступ слева
    pad_y: int          # отступ сверху


def letterbox(frame: np.ndarray, size: int = 640, fill: int = 114) -> Letterbox:
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return Letterbox(canvas, scale, pad_x, pad_y)


def to_original(box, lb: Letterbox, frame_shape) -> tuple[float, float, float, float]:
    """A34. Пересчёт рамки из координат 640×640 в координаты исходного кадра."""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box
    x1 = (x1 - lb.pad_x) / lb.scale
    x2 = (x2 - lb.pad_x) / lb.scale
    y1 = (y1 - lb.pad_y) / lb.scale
    y2 = (y2 - lb.pad_y) / lb.scale
    clip = lambda v, hi: float(min(max(v, 0.0), hi))
    return clip(x1, w - 1), clip(y1, h - 1), clip(x2, w - 1), clip(y2, h - 1)
