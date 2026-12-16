"""Загрузка настроек камер из cameras.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Зона по умолчанию — весь кадр (координаты относительные, 0..1)
FULL_FRAME = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
AZS_V3_DIR = Path("models/azs_v3")
DEFAULT_SINGLE_WEIGHTS = (
    AZS_V3_DIR / "azs_v3_vehicle_yolo26s_1920_hard_example_mining" / "weights" / "best.pt"
).as_posix()


@dataclass
class CameraConfig:
    id: str                      # короткий идентификатор, используется в именах файлов
    name: str                    # название камеры на карте maps.ufanet.ru (ищется по вхождению)
    number: str | None = None    # номер потока, если по названию камера находится неоднозначно
    roi: list[tuple[float, float]] = field(default_factory=lambda: list(FULL_FRAME))
    conf: float = 0.25           # порог уверенности детектора (A33)
    free_max: int = 2            # count <= free_max      -> «свободно»
    medium_max: int = 5          # count <= medium_max    -> «средне», иначе «очередь»
    map_url: str | None = None   # Карта города, если отличается от общей.
    k_live_page: str | None = None  # Страница публичного плеера Каменск-Live.


@dataclass
class AppConfig:
    map_url: str
    weights: str
    imgsz: int
    cameras: list[CameraConfig]
    nms_iou: float | None = None
    detector: str = "ensemble"

    def camera(self, cam_id: str) -> CameraConfig:
        for cam in self.cameras:
            if cam.id == cam_id:
                return cam
        known = ", ".join(c.id for c in self.cameras)
        raise KeyError(f"Камера '{cam_id}' не найдена в конфиге. Есть: {known}")


def load_config(path: str | Path) -> AppConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    # Старые конфиги с явно записанными весами выбирали одиночный детектор.
    detector = data.get("detector", "single" if data.get("weights") else "ensemble")
    if detector not in ("single", "ensemble"):
        raise ValueError("detector должен быть single или ensemble")
    nms_iou = data.get("nms_iou")
    if nms_iou is not None:
        nms_iou = float(nms_iou)
        if not 0 <= nms_iou <= 1:
            raise ValueError("nms_iou должен быть в диапазоне от 0 до 1")
    defaults = data.get("defaults", {})
    cameras = []
    for raw in data.get("cameras", []):
        merged = {**defaults, **raw}
        roi = merged.get("roi") or FULL_FRAME
        cameras.append(CameraConfig(
            id=str(merged["id"]),
            name=str(merged.get("name", "")),
            number=str(merged["number"]) if merged.get("number") else None,
            roi=[(float(x), float(y)) for x, y in roi],
            conf=float(merged.get("conf", 0.25)),
            free_max=int(merged.get("free_max", 2)),
            medium_max=int(merged.get("medium_max", 5)),
            map_url=merged.get("map_url"),
            k_live_page=merged.get("k_live_page"),
        ))
    return AppConfig(
        map_url=data.get("map_url", "https://maps.ufanet.ru/ufa"),
        weights=data.get("weights") or DEFAULT_SINGLE_WEIGHTS,
        imgsz=int(data.get("imgsz", 1920)),
        cameras=cameras,
        nms_iou=nms_iou,
        detector=detector,
    )
