"""A41–A43. Подсчёт машин в зоне АЗС и оценка загруженности."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .detector import Detection

FREE, MEDIUM, QUEUE = "свободно", "средне", "очередь"


@dataclass
class CountResult:
    count: int
    level: str
    in_zone: list[bool]          # для каждой рамки: попала ли она в зону


def roi_to_pixels(roi_rel, frame_shape) -> np.ndarray:
    """Относительные координаты зоны (0..1) -> пиксели конкретного кадра."""
    h, w = frame_shape[:2]
    return np.array([[round(x * w), round(y * h)] for x, y in roi_rel], dtype=np.int32)


def anchor_point(det: Detection) -> tuple[float, float]:
    """A41. Середина нижней границы рамки — примерно там колёса касаются асфальта."""
    x1, _, x2, y2 = det.box
    return (x1 + x2) / 2, y2


def inside(point, roi_px: np.ndarray) -> bool:
    """A42. Точка внутри многоугольника (на границе тоже считается внутри)."""
    return cv2.pointPolygonTest(roi_px, (float(point[0]), float(point[1])), False) >= 0


def congestion_level(count: int, free_max: int, medium_max: int) -> str:
    """A43. Уровень загруженности по порогам камеры."""
    if count <= free_max:
        return FREE
    if count <= medium_max:
        return MEDIUM
    return QUEUE


def count_in_zone(dets: list[Detection], roi_px: np.ndarray,
                  free_max: int, medium_max: int) -> CountResult:
    flags = [inside(anchor_point(d), roi_px) for d in dets]
    count = sum(flags)
    return CountResult(count, congestion_level(count, free_max, medium_max), flags)
