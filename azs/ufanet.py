"""A1. Получение кадров с публичных камер Уфанет.

Страница карты maps.ufanet.ru содержит данные всех камер прямо в HTML:
    marker.name = '...'; marker.server = '...'; marker.number = '...'; marker.token = '...';
Токены временные, поэтому список камер запрашивается заново при каждом запуске.
Кадр берётся из короткого ролика-превью: http://<server>/<number>/preview.mp4?token=<token>
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
from dataclasses import dataclass

import cv2
import numpy as np
import requests

log = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}
FIELD_RE = re.compile(r"marker\.(name|server|number|token)\s*=\s*(['\"])(.*?)\2", re.S)
FIELDS = ("name", "server", "number", "token")


@dataclass
class CameraStream:
    name: str
    server: str
    number: str
    token: str

    @property
    def preview_url(self) -> str:
        base = self.server if self.server.startswith("http") else f"http://{self.server}"
        return f"{base.rstrip('/')}/{self.number}/preview.mp4?token={self.token}"


def _unescape(value: str) -> str:
    """Названия иногда приходят как \\u0423\\u0444\\u0430 — раскодируем."""
    if "\\u" in value:
        try:
            return value.encode("latin-1", "backslashreplace").decode("unicode_escape")
        except UnicodeError:
            return value
    return value


def parse_streams(html: str) -> list[CameraStream]:
    """Собирает камеры из полей marker.* в порядке их появления в HTML."""
    streams: list[CameraStream] = []
    current: dict[str, str] = {}
    for match in FIELD_RE.finditer(html):
        key, value = match.group(1), _unescape(match.group(3))
        if key in current:          # началась новая камера, а предыдущая была неполной
            current = {}
        current[key] = value
        if all(f in current for f in FIELDS):
            streams.append(CameraStream(**{f: current[f] for f in FIELDS}))
            current = {}
    return streams


def fetch_streams(map_url: str, session: requests.Session | None = None,
                  timeout: float = 20, debug_html: str | None = None) -> list[CameraStream]:
    session = session or requests.Session()
    resp = session.get(map_url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = resp.encoding or "utf-8"
    streams = parse_streams(resp.text)
    if debug_html:
        with open(debug_html, "w", encoding="utf-8") as f:
            f.write(resp.text)
    if not streams:
        log.warning("На странице %s не найдено ни одной камеры. "
                    "Запусти с --debug-html page.html и посмотри разметку.", map_url)
    log.info("С карты %s получено камер: %d", map_url, len(streams))
    return streams


def _norm(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[‒-―−]", "-", text)   # все виды тире -> дефис
    text = re.sub(r"\s*-\s*", " - ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_stream(streams: list[CameraStream], name: str, number: str | None = None) -> CameraStream | None:
    if number:
        for s in streams:
            if s.number == number:
                return s
    key = _norm(name)
    exact = [s for s in streams if _norm(s.name) == key]
    if exact:
        return exact[0]
    partial = [s for s in streams if key in _norm(s.name)]
    if len(partial) > 1:
        log.warning("Камера '%s' неоднозначна (%d совпадений), беру первую: %s. "
                    "Укажи number в конфиге.", name, len(partial), partial[0].number)
    return partial[0] if partial else None


def grab_frame(stream: CameraStream, session: requests.Session | None = None,
               timeout: float = 20) -> np.ndarray | None:
    """Скачивает preview.mp4 и возвращает его первый кадр (BGR) или None."""
    session = session or requests.Session()
    try:
        resp = session.get(stream.preview_url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as e:
        log.error("Не удалось скачать превью камеры '%s': %s", stream.name, e)
        return None
    fd, path = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(resp.content)
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
    finally:
        os.remove(path)
    if not ok or frame is None:
        log.error("Превью камеры '%s' не декодируется (возможно, истёк токен)", stream.name)
        return None
    return frame
