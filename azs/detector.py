"""A3. Распознавание транспортных средств нейросетью YOLO26."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .preprocess import Letterbox, letterbox, to_original

VEHICLE_NAMES = ("car", "bus", "truck", "vehicle")
RU_NAMES = {"car": "легковая", "bus": "автобус", "truck": "грузовик", "vehicle": "транспорт"}
MIN_CONF = 0.01


@dataclass
class Detection:
    label: str                                   # car / bus / truck / vehicle
    conf: float
    box: tuple[float, float, float, float]       # x1, y1, x2, y2 в пикселях исходного кадра


class VehicleDetector:
    def __init__(self, weights: str = "yolo26s.pt", imgsz: int = 640, device: str | None = None,
                 *, nms_iou: float | None = None):
        from ultralytics import YOLO   # тяжёлый импорт — только когда реально нужна сеть
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.device = device
        self.nms_iou = nms_iou
        # id классов берём из самой модели: у дообученной модели нумерация может отличаться от COCO
        self.vehicle_ids = {i: n for i, n in self.model.names.items() if n in VEHICLE_NAMES}
        if not self.vehicle_ids:
            raise ValueError(f"В модели {weights} нет классов {VEHICLE_NAMES}: {self.model.names}")

    def raw_predict(self, lb: Letterbox) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A31. Прямой проход сети. Порог занижен: отсев делаем сами на шаге A33."""
        res = self.model.predict(lb.image, imgsz=self.imgsz, conf=MIN_CONF,
                                 iou=self.nms_iou, device=self.device, verbose=False)[0]
        b = res.boxes
        return b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()

    def detect(self, frame: np.ndarray, conf: float = 0.25, dup_iou: float = 0.7) -> list[Detection]:
        lb = letterbox(frame, self.imgsz)                       # A2
        boxes, classes, scores = self.raw_predict(lb)           # A31
        candidates: list[Detection] = []
        for i in range(len(classes)):
            label = self.vehicle_ids.get(int(classes[i]))
            if label is None:                                   # A32: не транспорт
                continue
            if scores[i] < conf:                                # A33: ниже порога
                continue
            candidates.append(Detection(label, float(scores[i]), tuple(map(float, boxes[i]))))
        kept = remove_duplicates(candidates, dup_iou)           # A33: дубли между классами
        return [Detection(d.label, d.conf, to_original(d.box, lb, frame.shape))   # A34
                for d in kept]


def iou(a, b) -> float:
    """Отношение площади пересечения рамок к площади объединения."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def remove_duplicates(dets: list[Detection], thr: float = 0.7) -> list[Detection]:
    """Сеть может выдать на одну машину две рамки разных классов (car и bus).
    Из каждой группы сильно перекрытых рамок оставляем самую уверенную."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda d: d.conf, reverse=True):
        if all(iou(d.box, k.box) < thr for k in kept):
            kept.append(d)
    return kept
