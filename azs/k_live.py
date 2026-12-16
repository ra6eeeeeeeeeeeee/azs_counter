"""Получение кадров из публичных HLS-трансляций Каменск-Live."""

from html.parser import HTMLParser
import logging
from time import monotonic
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests

log = logging.getLogger(__name__)
PLAYER_API = "https://app.k-live.ru/api/api.php"
URL_TTL = 120  # Плеер обновляет подписанную ссылку каждые четыре минуты.


class PlayerSource(HTMLParser):
    def __init__(self):
        super().__init__()
        self.value = ""

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "input" and attributes.get("id") == "design_hl":
            self.value = (attributes.get("value") or "").strip()


def resolve_stream(page: str, session: requests.Session) -> str:
    response = session.get(page, timeout=10)
    response.raise_for_status()
    player = PlayerSource()
    player.feed(response.text)
    source = player.value
    if source.startswith("flow_"):
        response = session.get(PLAYER_API, params={"get": "301", "stream": source},
                               headers={"Referer": page}, timeout=10)
        response.raise_for_status()
        playback = response.json()
        if not isinstance(playback, dict) or not playback.get("success"):
            raise ValueError("плеер не выдал ссылку на трансляцию")
        source = playback.get("hls_url") or ""
    if not isinstance(source, str) or urlsplit(source).scheme not in ("http", "https"):
        raise ValueError("на странице отсутствует адрес трансляции")
    return source


class KLive:
    def __init__(self):
        self.streams: dict[str, tuple[float, str]] = {}

    def grab(self, page: str, session: requests.Session) -> np.ndarray | None:
        expires, source = self.streams.get(page, (0, ""))
        try:
            if monotonic() >= expires:
                source = resolve_stream(page, session)
                self.streams[page] = (monotonic() + URL_TTL, source)
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000,
            ])
            try:
                ok, frame = cap.read()
            finally:
                cap.release()
            if ok and frame is not None:
                return frame
            log.warning("K-Live: не удалось прочитать кадр (%s)", page)
        except (requests.RequestException, ValueError, cv2.error) as error:
            log.warning("K-Live: не удалось получить кадр (%s): %s", page, error)
        self.streams.pop(page, None)
        return None
