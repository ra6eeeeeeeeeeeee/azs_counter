"""A44. Визуализация: зона АЗС, рамки машин, подпись с числом и уровнем."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .counter import FREE, MEDIUM, CountResult, anchor_point
from .detector import Detection

GREEN, GRAY, YELLOW = (60, 200, 60), (150, 150, 150), (0, 215, 255)
LEVEL_COLORS = {FREE: (60, 200, 60), MEDIUM: (0, 190, 255), "очередь": (40, 40, 230)}
FONT_CANDIDATES = ["arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                   "/System/Library/Fonts/Supplemental/Arial.ttf", "C:/Windows/Fonts/arial.ttf"]


def _font(size: int):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _put_texts(img: np.ndarray, items) -> np.ndarray:
    """OpenCV не умеет кириллицу, поэтому текст рисуем через Pillow."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for (x, y), text, size, color_bgr, bg in items:
        font = _font(size)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        x = max(4 - l, min(x, pil.width - 5 - r))
        y = max(3 - t, min(y, pil.height - 4 - b))
        if bg:
            draw.rectangle((x + l - 4, y + t - 3, x + r + 4, y + b + 3), fill=(0, 0, 0))
        draw.text((x, y), text, font=font, fill=color_bgr[::-1])
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_result(frame: np.ndarray, dets: list[Detection], res: CountResult,
                roi_px: np.ndarray, title: str = "") -> np.ndarray:
    out = frame.copy()
    # полупрозрачная заливка зоны
    overlay = out.copy()
    cv2.fillPoly(overlay, [roi_px], YELLOW)
    out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
    cv2.polylines(out, [roi_px], True, YELLOW, 2)

    scale = max(frame.shape[:2]) / 1000
    thick = max(1, round(2 * scale))
    max_label_size = max(13, round(13 * scale))
    labels = []
    for det, ok in zip(dets, res.in_zone):
        color = GREEN if ok else GRAY
        x1, y1, x2, y2 = map(round, det.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        ax, ay = map(round, anchor_point(det))
        cv2.circle(out, (ax, ay), max(3, thick + 1), color, -1)
        label_size = min(max_label_size, max(11, round((y2 - y1) * 0.55)))
        label_y = y1 - label_size - 6
        if label_y < 0:
            label_y = y1 + thick
        labels.append(((x1 + 4, label_y), f"{det.label} {det.conf:.2f}", label_size, color, True))

    head = f"{title}  |  в зоне АЗС: {res.count}  |  {res.level}".strip(" |")
    labels.append(((10, 10), head, max(16, round(26 * scale)), LEVEL_COLORS.get(res.level, GREEN), True))
    return _put_texts(out, labels)
