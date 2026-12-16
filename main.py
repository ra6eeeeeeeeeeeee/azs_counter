"""Подсчёт машин на АЗС и сбор кадров публичных камер."""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import requests
from yaml import YAMLError

from azs.config import AppConfig, CameraConfig, FULL_FRAME, load_config
from azs.counter import count_in_zone, roi_to_pixels
from azs.detector import MIN_CONF
from azs.k_live import KLive
from azs.metrics import FrameMetrics, measure_frame, read_label_names, read_targets, summarize
from azs.ufanet import CameraStream, fetch_streams, find_stream, grab_frame

log = logging.getLogger("azs")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class RunSummary:
    attempted: int = 0
    frames: int = 0
    detections: int = 0
    in_zone: int = 0
    confidence_sum: float = 0.0
    detector_ms: float = 0.0
    labelled: list[FrameMetrics] = field(default_factory=list)

    def print(self, mode: str, weights: str, attempted: int, conf: float = 0.25, *, ultralytics_ap=False):
        print(f"\nИтоги {mode} | модель: {weights} | кадры: {self.frames}/{attempted} | "
              f"всего ТС: {self.detections} | в зоне: {self.in_zone}")
        mean_conf = f"{self.confidence_sum / self.detections:.1%}" if self.detections else "—"
        mean_ms = f"{self.detector_ms / self.frames:.1f} мс/кадр" if self.frames else "—"
        print(f"Средняя уверенность обнаружений: {mean_conf} | время детекции: {mean_ms}")
        if not self.labelled:
            print("Точность (Accuracy, Precision, Recall, F1, mAP, MAE): нет кадров с эталонной разметкой.", flush=True)
            return
        metrics = summarize(self.labelled, conf, ultralytics_ap=ultralytics_ap)
        ap50 = "—" if metrics["ap50"] is None else f"{metrics['ap50']:.2%}"
        map50_95 = "—" if metrics["map50_95"] is None else f"{metrics['map50_95']:.2%}"
        accuracy = ("—" if metrics["accuracy"] is None else
                    f"{metrics['accuracy']:.2%} ({metrics['class_correct']}/{metrics['class_matched']})")
        print(f"Точность на {len(self.labelled)} размеченных кадрах | порог: {conf:g} | "
              f"TP/FP/FN: {metrics['tp']}/{metrics['fp']}/{metrics['fn']} | "
              f"Precision: {metrics['precision']:.2%} | Recall: {metrics['recall']:.2%} | "
              f"F1: {metrics['f1']:.2%} | AP50: {ap50} | mAP50–95: {map50_95} | Accuracy (классы): {accuracy}")
        print(f"Ошибка подсчёта в зоне (MAE): {metrics['count_mae']:.2f} ТС/кадр | "
              f"Точный счёт: {metrics['count_exact']:.2%}")
        print(f"Наличие ТС в зоне подсчёта по кадрам | TN: {metrics['presence_tn']} | "
              f"Accuracy: {metrics['presence_accuracy']:.2%} | "
              f"TP/FP/FN: {metrics['presence_tp']}/{metrics['presence_fp']}/{metrics['presence_fn']}", flush=True)


class Pipeline:
    """A0: кадр -> (A2, A3) детекция -> (A4) подсчёт, уровень, картинка."""

    def __init__(self, cfg: AppConfig, out_dir: Path, weights: str | None = None, device: str | None = None):
        self.is_ensemble = weights is None and cfg.detector == "ensemble"
        if self.is_ensemble:
            from azs.ensemble import MODEL_NAME, EnsembleDetector

            self.weights = MODEL_NAME
            self.detector = EnsembleDetector(device)
        else:
            from azs.detector import VehicleDetector

            self.weights = weights or cfg.weights
            self.detector = VehicleDetector(self.weights, cfg.imgsz, device, nms_iou=cfg.nms_iou)
        self.matcher = None
        self.out_dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = out_dir / "results.csv"

    def process(self, frame, cam: CameraConfig, source: str, summary: RunSummary,
                label_path: Path | None = None, label_names: dict[int, str] | None = None,
                *, gray=None):
        from azs.visualize import draw_result

        targets = (read_targets(label_path, frame.shape[1], frame.shape[0], label_names)
                   if label_path is not None else None)
        start = time.perf_counter()
        if self.is_ensemble:
            predictions = self.detector.detect(frame, cam.conf if targets is None else 0, gray=gray)
        else:
            predictions = self.detector.detect(frame, cam.conf if targets is None else MIN_CONF)
        latency = (time.perf_counter() - start) * 1000
        dets = predictions if targets is None else [det for det in predictions if det.conf >= cam.conf]
        roi_px = roi_to_pixels(cam.roi, frame.shape)
        res = count_in_zone(dets, roi_px, cam.free_max, cam.medium_max)      # A41–A43
        image = draw_result(frame, dets, res, roi_px, cam.id)                # A44

        now = datetime.now()
        stamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        img_path = self.out_dir / f"{cam.id}_{stamp}_{now.microsecond:06d}_{Path(source).stem}.jpg"
        if not cv2.imwrite(str(img_path), image):
            raise OSError(f"Не удалось сохранить кадр: {img_path}")
        self._append_csv(stamp, cam.id, source, len(dets), res.count, res.level, img_path.name)
        log.info("%-22s всего ТС: %2d | в зоне АЗС: %2d | %s", cam.id, len(dets), res.count, res.level)
        summary.frames += 1
        summary.detections += len(dets)
        summary.in_zone += res.count
        summary.confidence_sum += sum(det.conf for det in dets)
        summary.detector_ms += latency
        if targets is not None:
            expected = count_in_zone(targets, roi_px, cam.free_max, cam.medium_max)
            if self.is_ensemble:
                from azs.ensemble import ROOT, DetectionValidator, match_ap

                labels = np.asarray([target.box for target in targets], np.float32).reshape(-1, 4)
                boxes = np.asarray([(*det.box, det.conf) for det in predictions], np.float32).reshape(-1, 5)
                if self.matcher is None:
                    self.matcher = DetectionValidator(save_dir=ROOT)
                matches = match_ap(self.matcher, labels, boxes)
                summary.labelled.append(FrameMetrics(boxes[:, 4], matches, len(labels), expected.count,
                                                     res.count, latency))
            else:
                summary.labelled.append(measure_frame(predictions, targets, expected.count, res.count, latency))
        return res

    def _append_csv(self, *row):
        new = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            if new:
                w.writerow(["время", "камера", "источник", "всего_ТС", "в_зоне", "уровень", "файл"])
            w.writerow(row)


def save_raw_frame(out: Path, frame, cam: CameraConfig, _source: str, summary: RunSummary):
    folder = out / cam.id
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    path = folder / f"{cam.id}_{stamp}_{uuid4().hex}.jpg"
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 98])
    if not ok:
        raise OSError(f"Не удалось закодировать кадр: {path}")
    pending = path.with_suffix(".tmp")
    try:
        pending.write_bytes(encoded.tobytes())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    summary.frames += 1
    log.info("Сохранено: %s (%d×%d)", path, frame.shape[1], frame.shape[0])


def run_live(cfg: AppConfig, k_live: KLive, cameras: list[CameraConfig], debug_html: str | None,
             process_frame,
             limit: int | None = None) -> RunSummary:
    summary = RunSummary()
    catalogs: dict[str, list[CameraStream] | None] = {}
    with requests.Session() as session:
        for cam in cameras:
            summary.attempted += 1
            if cam.k_live_page:
                frame = k_live.grab(cam.k_live_page, session)
                source = f"live_k_live_{cam.id}"
            else:
                map_url = cam.map_url or cfg.map_url
                if map_url not in catalogs:
                    debug_path = debug_html
                    if debug_html and catalogs:
                        path = Path(debug_html)
                        debug_path = str(path.with_stem(f"{path.stem}-{len(catalogs) + 1}"))
                    try:
                        catalogs[map_url] = fetch_streams(map_url, session, debug_html=debug_path)
                    except requests.RequestException as e:
                        log.error("Карта камер недоступна (%s): %s", map_url, e)
                        catalogs[map_url] = None
                streams = catalogs[map_url]
                if streams is None:
                    continue
                stream = find_stream(streams, cam.name, cam.number)
                if stream is None:
                    log.error("%-22s не найдена на карте (name='%s')", cam.id, cam.name)
                    continue
                frame = grab_frame(stream, session)
                source = f"live_{stream.number}"
            if frame is None:
                continue
            process_frame(frame, cam, source, summary)
            if summary.frames == limit:
                break
    return summary


def iter_images(path: Path):
    if path.is_dir():
        yield from sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    else:
        yield path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Подсчёт машин на АЗС по публичным камерам")
    ap.add_argument("--config", default="cameras.yaml")
    ap.add_argument("--out", help="папка результатов (results, для collect — datasets/azs_raw)")
    ap.add_argument("--weights", help="запустить один чекпоинт вместо профиля детекции из конфига")
    ap.add_argument("--device", help="cpu, 0 (GPU) и т. п.")
    sub = ap.add_subparsers(dest="mode", required=True)

    p_live = sub.add_parser("live", help="кадры с камер в реальном времени")
    p_collect = sub.add_parser("collect", help="собирать исходные кадры без распознавания")
    for parser in (p_live, p_collect):
        parser.add_argument("--camera", help="id камеры из конфига (по умолчанию все)")
        parser.add_argument("--loop", type=int, metavar="N",
                            help="пауза в секундах между обходами камер. Без флага паузы нет. "
                                 "Для одного обхода укажи 0 без --count")
        parser.add_argument("--count", type=int, metavar="N", help="общее число кадров для сохранения")
        parser.add_argument("--debug-html", help="сохранить HTML карты в файл (для отладки)")

    p_img = sub.add_parser("image", help="обработать свои фото: файл или папку")
    p_img.add_argument("path")
    p_img.add_argument("--camera", help="id камеры, чья зона и пороги применяются")
    p_img.add_argument("--labels", type=Path, help="папка с YOLO-разметкой для расчёта метрик точности")
    p_img.add_argument("--label-data", type=Path, help="YOLO data.yaml с названиями классов эталона")

    p_grab = sub.add_parser("grab", help="сохранить текущий кадр камеры")
    p_grab.add_argument("--camera", required=True)

    p_list = sub.add_parser("list", help="показать камеры с карты")
    p_list.add_argument("--grep", default="", help="фильтр по названию")
    p_list.add_argument("--map-url", help="адрес карты города (по умолчанию из конфига)")

    args = ap.parse_args(argv)
    collecting = args.mode == "collect"
    if args.mode in ("live", "collect"):
        parser = p_collect if collecting else p_live
        if args.count is not None and args.count <= 0:
            parser.error("--count должен быть больше нуля")
        if args.loop is not None and args.loop < 0:
            parser.error("--loop должен быть неотрицательным")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    out = Path(args.out or ("datasets/azs_raw" if collecting else "results"))

    if args.mode == "list":
        for s in fetch_streams(args.map_url or cfg.map_url):
            if args.grep.lower() in s.name.lower():
                print(f"{s.number:>14}  {s.name}")
        return

    if args.mode == "grab":
        cam = cfg.camera(args.camera)
        if cam.k_live_page:
            with requests.Session() as session:
                frame = KLive().grab(cam.k_live_page, session)
        else:
            map_url = cam.map_url or cfg.map_url
            try:
                streams = fetch_streams(map_url)
            except requests.RequestException as e:
                sys.exit(f"Карта камер недоступна ({map_url}): {e}")
            stream = find_stream(streams, cam.name, cam.number)
            frame = grab_frame(stream) if stream else None
        if frame is None:
            sys.exit("Кадр получить не удалось")
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{cam.id}_frame.jpg"
        if not cv2.imwrite(str(path), frame):
            sys.exit(f"Не удалось сохранить кадр: {path}")
        print(f"Сохранено: {path}  ({frame.shape[1]}×{frame.shape[0]})")
        return

    if args.mode == "image":
        cam = cfg.camera(args.camera) if args.camera else CameraConfig(id="photo", name="", roi=list(FULL_FRAME))
        images = list(iter_images(Path(args.path)))
        if args.label_data and args.labels is None:
            p_img.error("--label-data требует --labels")
        try:
            label_names = read_label_names(args.label_data) if args.label_data else None
        except (OSError, ValueError, YAMLError) as exc:
            p_img.error(str(exc))
        if args.labels is not None:
            if not images or len({image.stem for image in images}) != len(images):
                p_img.error("Для оценки нужны кадры с уникальными именами без расширения")
            for image in images:
                label_path = args.labels / f"{image.stem}.txt"
                if not label_path.is_file():
                    p_img.error(f"Нет эталонной разметки: {label_path}. Для пустого кадра нужен пустой TXT.")
        pipe = Pipeline(cfg, out, args.weights, args.device)
        summary = RunSummary()
        for img_path in images:
            try:
                encoded = np.fromfile(img_path, np.uint8)
            except OSError:
                log.error("Не читается: %s", img_path)
                continue
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
            if frame is None:
                log.error("Не читается: %s", img_path)
                continue
            label_path = args.labels / f"{img_path.stem}.txt" if args.labels is not None else None
            gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE) if pipe.is_ensemble else None
            pipe.process(frame, cam, str(img_path), summary, label_path, label_names, gray=gray)
        summary.print("image", pipe.weights, len(images), cam.conf, ultralytics_ap=pipe.is_ensemble)
        print(f"Готово, результаты в {out.resolve()}")
        return

    cameras = [cfg.camera(args.camera)] if args.camera else cfg.cameras
    if collecting:
        process_frame = partial(save_raw_frame, out)
    else:
        pipe = Pipeline(cfg, out, args.weights, args.device)
        process_frame = pipe.process
    k_live = KLive()
    saved = 0
    while True:
        remaining = args.count - saved if args.count is not None else None
        summary = run_live(cfg, k_live, cameras, args.debug_html, process_frame, limit=remaining)
        saved += summary.frames
        if collecting:
            print(f"Сбор кадров | за обход: {summary.frames}/{summary.attempted} | "
                  f"всего сохранено: {saved}", flush=True)
        else:
            summary.print("live", pipe.weights, summary.attempted)
        if saved == args.count:
            print(f"Готово: сохранено {saved} из {args.count} кадров.")
            break
        if args.loop:
            log.info("Следующий обход через %d с. Для остановки нажми Ctrl+C.", args.loop)
            time.sleep(args.loop)
        elif args.count is None and args.loop == 0:
            break
        elif args.count is not None and not summary.frames:
            sys.exit(f"За проход не получено ни одного кадра. Сохранено {saved} из {args.count} кадров.")


if __name__ == "__main__":
    main()
