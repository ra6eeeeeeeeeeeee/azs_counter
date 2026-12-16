"""Оценка итогового ансамбля AZS и сравнение отдельных моделей."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from yaml import YAMLError

from .config import FULL_FRAME, CameraConfig, load_config
from .counter import count_in_zone, roi_to_pixels
from .detector import MIN_CONF, Detection, VehicleDetector, iou
from .metrics import (FrameMetrics, IOU_THRESHOLDS, classification_totals, detection_totals,
                      measure_frame, read_label_names, read_targets, summarize)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ACCEPTED_TEST_EXCLUDED = ("zaki_validi_", "okt_revolyucii_")
CASE_NAMES = {
    "small": "Мелкие объекты", "large": "Крупные объекты", "overlap": "Перекрытие",
    "dark": "Яркость < 70", "bright": "Яркость ≥ 70", "crowded": "Три ТС и более",
    "empty": "Без объектов",
}


def frame_cases(targets: list[Detection], width: int, height: int, brightness: float) -> list[str]:
    areas = [(x2 - x1) * (y2 - y1) / (width * height) for x1, y1, x2, y2 in (t.box for t in targets)]
    conditions = {
        "small": any(area <= 0.02 for area in areas),
        "large": any(area >= 0.10 for area in areas),
        "overlap": any(iou(a.box, b.box) >= 0.10 for a, b in combinations(targets, 2)),
        "dark": brightness < 70,
        "bright": brightness >= 70,
        "crowded": len(targets) >= 3,
        "empty": not targets,
    }
    return [case for case, includes in conditions.items() if includes]


def read_image(path: Path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение {path}")
    return image


def evaluate(detector, images: list[Path], label_dir: Path, camera: CameraConfig, conf: float,
             *, per_frame: bool = False, label_names: dict[int, str] | None = None,
             fused=None, camera_by_image=None, camera_rois=False):
    if not images:
        raise ValueError("Папка изображений пуста")
    if fused is None:
        detector.detect(read_image(images[0]), MIN_CONF)  # Прогрев вне замера.
    else:
        from .ensemble import ROOT, DetectionValidator, match_ap

        fused_frames, runtimes = fused
        by_name = {path.name: path for path in images}
        images = [by_name[name] for name in fused_frames]
        matcher = DetectionValidator(save_dir=ROOT)
    groups = defaultdict(list)
    rows = []
    for path in images:
        image = read_image(path)
        height, width = image.shape[:2]
        brightness = float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean())
        resolution = f"{width}x{height}"
        if fused is None:
            targets = read_targets(label_dir / f"{path.stem}.txt", width, height, label_names)
            start = perf_counter()
            predictions = detector.detect(image, MIN_CONF)
            latency = (perf_counter() - start) * 1000
        else:
            labels, _, boxes = fused_frames[path.name]
            targets = [Detection("vehicle", 1.0, tuple(box)) for box in labels]
            predictions = [Detection("vehicle", float(row[4]), tuple(row[:4])) for row in boxes]
            latency = runtimes[path.name]
        cases = frame_cases(targets, width, height, brightness)
        accepted = [prediction for prediction in predictions if prediction.conf >= conf]
        image_camera = (camera_by_image or {}).get(path.name)
        frame_camera = image_camera if camera_rois else camera
        roi = roi_to_pixels(frame_camera.roi, image.shape)
        expected = count_in_zone(targets, roi, frame_camera.free_max, frame_camera.medium_max)
        predicted = count_in_zone(accepted, roi, frame_camera.free_max, frame_camera.medium_max)
        if fused is None:
            frame = measure_frame(predictions, targets, expected.count, predicted.count, latency)
        else:
            frame = FrameMetrics(boxes[:, 4], match_ap(matcher, labels, boxes), len(labels),
                                 expected.count, predicted.count, latency)
        groups["all", "all"].append(frame)
        if image_camera is not None:
            groups["camera", image_camera.id].append(frame)
        groups["resolution", resolution].append(frame)
        cardinality = str(len(targets)) if len(targets) < 3 else "3+"
        groups["objects_per_frame", cardinality].append(frame)
        for case in cases:
            groups["case", case].append(frame)
        if per_frame:
            tp, fp, fn = detection_totals(frame.scores, frame.matches, frame.targets, conf)
            correct, total = classification_totals([frame], conf)
            rows.append((path.name, resolution, f"{brightness:.1f}", len(targets), tp, fp, fn,
                         as_percent(correct / total if total else None),
                         f"{expected.count} → {predicted.count}", f"{expected.level} → {predicted.level}",
                         f"{latency:.2f}", ", ".join(CASE_NAMES[case] for case in cases)))
    return groups, rows


def print_table(headers, rows):
    cells = [tuple(map(str, row)) for row in [headers, *rows]]
    widths = [max(map(len, column)) for column in zip(*cells)]
    for index, row in enumerate(cells):
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
        if index == 0:
            print("  ".join("-" * width for width in widths))


def as_percent(value):
    return "—" if value is None else f"{value:.2%}"


def summarize_groups(groups, conf, *, ultralytics_ap=False):
    results = {key: summarize(frames, conf, ultralytics_ap=ultralytics_ap)
               for key, frames in groups.items()}
    overall = results["all", "all"]
    camera_groups = [metrics for (scope, _), metrics in results.items() if scope == "camera"]
    scores = [metrics["map50_95"] for metrics in camera_groups if metrics["map50_95"] is not None]
    complete = sum(metrics["frames"] for metrics in camera_groups) == overall["frames"]
    overall["camera_macro"] = float(np.mean(scores)) if complete and scores else None
    overall["camera_count"] = len(scores) if complete else 0
    return results


def camera_map_text(metrics):
    value = as_percent(metrics["camera_macro"])
    count = metrics["camera_count"]
    return f"{value} ({count} камер)" if count else value


def print_summary(name, metrics, attempted, conf):
    print(f"\nИтоги evaluate | модель: {name} | кадры: {metrics['frames']}/{attempted} | "
          f"всего ТС: {metrics['predictions']} | в зоне: {metrics['count_predicted']}")
    confidence = metrics["confidence_mean"]
    mean_conf = "—" if confidence is None else f"{confidence:.1%}"
    print(f"Средняя уверенность обнаружений: {mean_conf} | "
          f"время детекции: {metrics['latency_mean_ms']:.1f} мс/кадр")
    print(f"Точность на {metrics['frames']} размеченных кадрах | порог: {conf:g} | "
          f"Accuracy (классы): {as_percent(metrics['accuracy'])} | "
          f"Precision: {metrics['precision']:.2%} | Recall: {metrics['recall']:.2%} | "
          f"F1: {metrics['f1']:.2%} | AP50: {as_percent(metrics['ap50'])} | "
          f"AP75: {as_percent(metrics['ap75'])} | mAP50–95: {as_percent(metrics['map50_95'])} | "
          f"mAP50–95 в среднем по камерам: {camera_map_text(metrics)} | "
          f"MAE: {metrics['count_mae']:.2f} ТС/кадр")
    print(f"Наличие ТС в зоне подсчёта по кадрам | TN: {metrics['presence_tn']} | "
          f"Accuracy: {metrics['presence_accuracy']:.2%} | "
          f"TP/FP/FN: {metrics['presence_tp']}/{metrics['presence_fp']}/{metrics['presence_fn']}")


def print_overall(results):
    print("\nОбщее сравнение")
    metrics = [
        ("Кадры", "frames", str), ("Эталонные рамки", "targets", str),
        ("TP", "tp", str), ("FP", "fp", str), ("FN", "fn", str),
        ("Precision", "precision", as_percent), ("Recall", "recall", as_percent),
        ("TN (кадры без ТС в зоне)", "presence_tn", str),
        ("TP (наличие ТС в зоне по кадрам)", "presence_tp", str),
        ("FP (наличие ТС в зоне по кадрам)", "presence_fp", str),
        ("FN (наличие ТС в зоне по кадрам)", "presence_fn", str),
        ("Accuracy (наличие ТС в зоне по кадрам)", "presence_accuracy", as_percent),
        ("Accuracy (классы)", "accuracy", as_percent),
        ("Верные классы", "class_correct", str), ("Сопоставленные классы", "class_matched", str),
        ("F1", "f1", as_percent), ("AP50", "ap50", as_percent), ("AP75", "ap75", as_percent),
        ("mAP50–95", "map50_95", as_percent),
        ("mAP50–95 (среднее по камерам)", "camera_macro", as_percent),
        ("Камеры с оценкой AP", "camera_count", str), ("Точное совпадение счёта", "count_exact", as_percent),
    ]
    metrics.extend((label, key, "{:.2f}".format) for label, key in (
        ("MAE, ТС/кадр", "count_mae"), ("RMSE, ТС/кадр", "count_rmse"),
        ("Смещение, ТС/кадр", "count_bias"), ("Среднее время, мс", "latency_mean_ms"),
        ("Время P95, мс", "latency_p95_ms"), ("Размер весов, МиБ", "weights_mib"),
    ))
    metrics.extend((f"AP при IoU {iou:.2f}", f"ap_{iou:.2f}", as_percent) for iou in IOU_THRESHOLDS)
    print_table(("Метрика", *results), [
        (label, *(format_value(groups["all", "all"][key]) for groups in results.values()))
        for label, key, format_value in metrics
    ])


def print_accuracy(results):
    print("\nСводка точности по всем моделям и сценариям")
    headers = ("Сценарий", "Модель", "Кадры", "Рамки", "TP/FP/FN", "Precision", "Recall", "Accuracy", "F1",
               "AP50", "mAP50–95", "MAE", "Точный счёт")
    resolutions = sorted({key[1] for groups in results.values() for key in groups if key[0] == "resolution"})
    scenarios = {("all", "all"): "Вся выборка"}
    scenarios.update({("resolution", size): f"Размер {size}" for size in resolutions})
    scenarios.update({("objects_per_frame", count): f"{count} ТС в разметке" for count in ("0", "1", "2", "3+")})
    scenarios.update({("case", case): label for case, label in CASE_NAMES.items()})
    rows = []
    for scenario, label in scenarios.items():
        for name, groups in results.items():
            metrics = groups.get(scenario)
            if metrics is None:
                rows.append((label, name, 0, 0, *(["—"] * (len(headers) - 4))))
                continue
            totals = "/".join(str(metrics[key]) for key in ("tp", "fp", "fn"))
            rates = (as_percent(metrics[key]) for key in ("precision", "recall", "accuracy", "f1", "ap50", "map50_95"))
            rows.append((label, name, metrics["frames"], metrics["targets"], totals,
                         *rates, f"{metrics['count_mae']:.2f}", as_percent(metrics["count_exact"])))
    print_table(headers, rows)
    print("0 кадров — сценарий отсутствует в выборке. «—» — метрика недоступна.")


def model_argument(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Укажи модель в формате ИМЯ=ПУТЬ_К_ВЕСАМ")
    return name.strip(), Path(path.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--label-data", type=Path, help="YOLO data.yaml с названиями классов эталона")
    parser.add_argument("--baseline", type=Path, help="Путь к базовым весам.")
    parser.add_argument("--finetuned", type=Path, help="Путь к дообученным весам.")
    parser.add_argument("--model", action="append", default=[], type=model_argument, metavar="ИМЯ=ПУТЬ",
                        help="Модель для оценки. Можно указать несколько раз.")
    parser.add_argument("--per-frame", action="store_true", help="Вывести подробности по каждому кадру.")
    parser.add_argument("--config", default="cameras.yaml")
    zone = parser.add_mutually_exclusive_group()
    zone.add_argument("--camera", help="ID камеры для подсчёта в ROI. По умолчанию весь кадр.")
    zone.add_argument("--camera-rois", action="store_true", help="Для подсчёта брать ROI каждой камеры по имени файла.")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--map-only", action="store_true", help="Вывести итоговые AP50, AP75 и mAP50–95.")
    output.add_argument("--summary-only", action="store_true", help="Вывести краткие итоги без таблиц.")
    parser.add_argument("--accepted-test", action="store_true",
                        help="Фиксированный тест AZS без Заки Валиди и Октябрьской Революции.")
    parser.add_argument("--conf", type=float, help="По умолчанию порог камеры или 0,25.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    models = [(name, path) for name, path in (("Базовая", args.baseline), ("Дообученная", args.finetuned))
              if path is not None] + args.model
    use_ensemble = not models
    if args.accepted_test:
        if args.images is not None or args.labels is not None:
            parser.error("--accepted-test сам задаёт --images и --labels.")
        from .ensemble import DATASET

        args.images = DATASET / "test/images"
        args.labels = DATASET / "test/labels"
        args.label_data = args.label_data or DATASET / "data.yaml"
    if use_ensemble:
        from . import ensemble

        for path in (*ensemble.WEIGHTS.values(), ensemble.REFINER):
            if not path.is_file():
                parser.error(f"Файл итогового ансамбля не найден: {path}")
        if args.images is None and args.labels is None:
            args.images = ensemble.DATASET / "test/images"
            args.labels = ensemble.DATASET / "test/labels"
            args.label_data = args.label_data or ensemble.DATASET / "data.yaml"
    if args.images is None or args.labels is None:
        parser.error("Параметры --images и --labels задаются вместе.")
    if len({name for name, _ in models}) != len(models):
        parser.error("Имена моделей должны быть уникальными")
    for _, path in models:
        if not path.is_file():
            parser.error(f"Файл весов не найден: {path}")
    settings = load_config(args.config)
    camera = settings.camera(args.camera) if args.camera else CameraConfig("full_frame", "", roi=FULL_FRAME)
    conf = args.conf if args.conf is not None else camera.conf
    if not MIN_CONF <= conf <= 1:
        parser.error(f"--conf должен быть в диапазоне [{MIN_CONF}, 1]")
    images = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if args.accepted_test:
        images = [path for path in images if not path.name.startswith(ACCEPTED_TEST_EXCLUDED)]
    if not images or len({image.stem for image in images}) != len(images):
        parser.error("Нужны изображения с уникальными именами без расширения")
    if any(not (args.labels / f"{image.stem}.txt").is_file() for image in images):
        parser.error("Для каждого кадра нужен TXT; для пустого кадра используйте пустой файл")
    try:
        label_names = read_label_names(args.label_data) if args.label_data else None
    except (OSError, ValueError, YAMLError) as exc:
        parser.error(str(exc))
    by_prefix = sorted(settings.cameras, key=lambda cam: -len(cam.id))
    camera_by_image = {}
    for path in images:
        matched = camera if args.camera else next(
            (cam for cam in by_prefix if path.name.startswith(cam.id + "_")), None)
        if matched is None and args.camera_rois:
            parser.error(f"Не найден ID камеры для {path.name}")
        if matched is not None:
            camera_by_image[path.name] = matched
    area = "ROI каждой камеры" if args.camera_rois else args.camera or "весь кадр"
    if use_ensemble:
        print(f"Кадров: {len(images)} | Подсчёт: {area} | Устройство: {args.device} | "
              f"Ансамбль YOLO26s+m, TTA, WBF, коррекция рамок, ранжирование | Порог счёта: {conf:g}",
              flush=True)
    else:
        nms_iou = "авто" if settings.nms_iou is None else f"{settings.nms_iou:g}"
        print(f"Кадров на модель: {len(images)} | Подсчёт: {area} | "
              f"Устройство: {args.device} | Вход: {settings.imgsz} | IoU NMS: {nms_iou} | "
              f"Порог: {conf:g} | AP от: {MIN_CONF:g}")
    results = {}
    details = {}
    model_names = {}
    if use_ensemble:
        label_names = label_names or {0: "vehicle"}
        try:
            fused = ensemble.predict(images, args.labels, label_names, args.device)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        groups, rows = evaluate(None, images, args.labels, camera, conf, per_frame=args.per_frame,
                                label_names=label_names, fused=fused, camera_by_image=camera_by_image,
                                camera_rois=args.camera_rois)
        name = "Ансамбль AZS"
        results[name] = summarize_groups(groups, conf, ultralytics_ap=True)
        results[name]["all", "all"]["weights_mib"] = sum(path.stat().st_size for path in ensemble.WEIGHTS.values()) / 2**20
        details[name] = rows
        model_names[name] = name
    for name, weights in models:
        size = weights.stat().st_size / 2**20
        print(f"Модель {name}: {weights}", flush=True)
        detector = VehicleDetector(str(weights), settings.imgsz, args.device, nms_iou=settings.nms_iou)
        groups, rows = evaluate(detector, images, args.labels, camera, conf,
                                per_frame=args.per_frame, label_names=label_names,
                                camera_by_image=camera_by_image, camera_rois=args.camera_rois)
        del detector
        results[name] = summarize_groups(groups, conf)
        results[name]["all", "all"]["weights_mib"] = size
        details[name] = rows
        model_names[name] = str(weights)
    if args.map_only:
        for name, groups in results.items():
            metrics = groups["all", "all"]
            ap50, ap75, map_value = (as_percent(metrics[key]) for key in ("ap50", "ap75", "map50_95"))
            raw = metrics["map50_95"]
            value = "—" if raw is None else f"{raw:.4f} ({map_value})"
            print(f"{name} | AP50: {ap50} | AP75: {ap75} | mAP50–95: {value} | "
                  f"mAP50–95 в среднем по камерам: {camera_map_text(metrics)}")
        return
    if args.summary_only:
        for name, groups in results.items():
            print_summary(model_names[name], groups["all", "all"], len(images), conf)
        return
    print_overall(results)
    if args.per_frame:
        headers = ("Кадр", "Размер", "Яркость", "Рамки", "TP", "FP", "FN", "Accuracy", "Счёт: эталон → модель",
                   "Уровень: эталон → модель", "мс", "Сценарии")
        for name, rows in details.items():
            print(f"\nПокадровые результаты модели {name}")
            print_table(headers, rows)
    print_accuracy(results)
    for name, groups in results.items():
        print_summary(model_names[name], groups["all", "all"], len(images), conf)


if __name__ == "__main__":
    main()
