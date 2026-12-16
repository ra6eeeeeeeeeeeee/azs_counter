"""Метрики детекции транспорта и подсчёта по кадрам."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .detector import VEHICLE_NAMES, Detection, iou


IOU_THRESHOLDS = np.arange(50, 100, 5) / 100


@dataclass
class FrameMetrics:
    scores: np.ndarray
    matches: np.ndarray
    targets: int
    expected_count: int
    predicted_count: int
    latency_ms: float
    class_matches: tuple[tuple[float, bool], ...] = ()


def read_label_names(path: Path) -> dict[int, str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names or any(
        type(index) is not int or index < 0 or name not in VEHICLE_NAMES
        for index, name in names.items()
    ):
        raise ValueError(f"{path}: в names ожидаются ID и имена классов {', '.join(VEHICLE_NAMES)}")
    return names


def read_targets(path: Path, width: int, height: int,
                 label_names: dict[int, str] | None = None) -> list[Detection]:
    names = {0: "vehicle"} if label_names is None else label_names
    targets = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_id, x, y, w, h = map(float, line.split())
            if class_id not in names or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: ожидается ID из {sorted(names)} и нормированный bbox") from exc
        box = (max(0, x - w / 2) * width, max(0, y - h / 2) * height,
               min(1, x + w / 2) * width, min(1, y + h / 2) * height)
        targets.append(Detection(names[class_id], 1.0, box))
    return targets


def match_detections(predictions: list[Detection], targets: list[Detection]):
    """Сопоставляет рамки транспорта в порядке убывания уверенности."""
    scores, matches, _ = _match_detections(predictions, targets)
    return scores, matches


def _match_detections(predictions: list[Detection], targets: list[Detection]):
    ordered = sorted(predictions, key=lambda item: item.conf, reverse=True)
    scores = np.array([item.conf for item in ordered], dtype=float)
    matches = np.zeros((len(ordered), len(IOU_THRESHOLDS)), dtype=bool)
    class_matches = []
    overlaps = np.array([[iou(p.box, t.box) for t in targets] for p in ordered])
    for column, threshold in enumerate(IOU_THRESHOLDS):
        available = np.ones(len(targets), dtype=bool)
        for index, row in enumerate(overlaps):
            eligible = np.flatnonzero(available & (row >= threshold))
            if eligible.size:
                target = eligible[np.argmax(row[eligible])]
                matches[index, column] = True
                available[target] = False
                if column == 0 and targets[target].label != "vehicle":
                    prediction = ordered[index]
                    class_matches.append((prediction.conf, prediction.label == targets[target].label))
    return scores, matches, tuple(class_matches)


def measure_frame(predictions: list[Detection], targets: list[Detection],
                  expected_count: int, predicted_count: int, latency_ms: float) -> FrameMetrics:
    scores, matches, class_matches = _match_detections(predictions, targets)
    return FrameMetrics(scores, matches, len(targets), expected_count, predicted_count, latency_ms, class_matches)


def classification_totals(frames: list[FrameMetrics], conf: float) -> tuple[int, int]:
    correct = total = 0
    for frame in frames:
        for score, class_correct in frame.class_matches:
            if score >= conf:
                total += 1
                correct += class_correct
    return correct, total


def detection_totals(scores, matches, targets: int, conf: float):
    selected = scores >= conf
    tp = int(matches[selected, 0].sum())
    return tp, int(selected.sum()) - tp, targets - tp


def average_precision(matches: np.ndarray, targets: int) -> list[float | None]:
    """Среднее интерполированной точности на 101 уровне полноты."""
    if not targets:
        return [None] * len(IOU_THRESHOLDS)
    if not len(matches):
        return [0.0] * len(IOU_THRESHOLDS)
    cumulative = matches.cumsum(axis=0)
    precision = cumulative / np.arange(1, len(matches) + 1)[:, None]
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    ap = []
    for column in range(len(IOU_THRESHOLDS)):
        recall = cumulative[:, column] / targets
        indices = np.searchsorted(recall, np.linspace(0, 1, 101))
        ap.append(float(np.append(envelope[:, column], 0)[indices].mean()))
    return ap


def summarize(frames: list[FrameMetrics], conf: float, *, ultralytics_ap: bool = False) -> dict:
    scores = np.concatenate([f.scores for f in frames])
    matches = np.concatenate([f.matches for f in frames])
    targets = sum(f.targets for f in frames)
    tp, fp, fn = detection_totals(scores, matches, targets, conf)
    correct, classified = classification_totals(frames, conf)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / targets if targets else 0.0
    if ultralytics_ap and targets and len(scores):
        from ultralytics.utils.metrics import ap_per_class

        ap = ap_per_class(matches, scores, np.zeros_like(scores), np.zeros(targets))[5][0]
    else:
        order = np.argsort(-scores, kind="stable")
        ap = average_precision(matches[order], targets)
    expected_counts = np.array([frame.expected_count for frame in frames])
    predicted_counts = np.array([frame.predicted_count for frame in frames])
    errors = predicted_counts - expected_counts
    expected_present = expected_counts > 0
    predicted_present = predicted_counts > 0
    latency = [f.latency_ms for f in frames]
    accepted_scores = scores[scores >= conf]
    return {
        "frames": len(frames), "targets": targets, "tp": tp, "fp": fp, "fn": fn,
        "predictions": len(accepted_scores), "count_predicted": int(predicted_counts.sum()),
        "confidence_mean": float(accepted_scores.mean()) if len(accepted_scores) else None,
        "presence_tp": int(np.count_nonzero(expected_present & predicted_present)),
        "presence_tn": int(np.count_nonzero(~expected_present & ~predicted_present)),
        "presence_fp": int(np.count_nonzero(~expected_present & predicted_present)),
        "presence_fn": int(np.count_nonzero(expected_present & ~predicted_present)),
        "presence_accuracy": float((expected_present == predicted_present).mean()),
        "precision": precision, "recall": recall,
        "accuracy": correct / classified if classified else None,
        "class_correct": correct, "class_matched": classified,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "ap50": ap[0], "ap75": ap[5], "map50_95": float(np.mean(ap)) if targets else None,
        "count_mae": float(np.abs(errors).mean()), "count_rmse": float(np.sqrt(np.square(errors).mean())),
        "count_bias": float(errors.mean()), "count_exact": float((errors == 0).mean()),
        "latency_mean_ms": float(np.mean(latency)), "latency_p95_ms": float(np.percentile(latency, 95)),
        **{f"ap_{threshold:.2f}": value for threshold, value in zip(IOU_THRESHOLDS, ap)},
    }
