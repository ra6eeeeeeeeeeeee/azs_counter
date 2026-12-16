"""Проверки логики без сети и без нейросети: python -m pytest tests  (или python tests/test_core.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from azs.counter import FREE, MEDIUM, QUEUE, anchor_point, congestion_level, count_in_zone, roi_to_pixels
from azs.detector import Detection, iou, remove_duplicates
from azs.metrics import FrameMetrics, match_detections, measure_frame, summarize
from azs.preprocess import letterbox, to_original
from azs.ufanet import find_stream, parse_streams

HTML = """
<script>
var marker = new ymaps.Placemark([54.7, 55.9]);
marker.name = 'ул. Комсомольская – ул. Лесотехникума';
marker.server = '136.169.226.74';
marker.number = '1589791046';
marker.token = 'a72874136d2c43608c226f7cfc6bde7f';
marker = new ymaps.Placemark([54.8, 56.0]);
marker.name = "Остановка ТСК Пушкинский Камера 1";
marker.server = "136.169.226.10";
marker.number = "1500000001";
marker.token = "deadbeef";
</script>
"""


def test_parse_and_find():
    streams = parse_streams(HTML)
    assert len(streams) == 2
    s = find_stream(streams, "ул. Комсомольская - ул. Лесотехникума")
    assert s and s.number == "1589791046"
    assert s.preview_url == "http://136.169.226.74/1589791046/preview.mp4?token=a72874136d2c43608c226f7cfc6bde7f"
    assert find_stream(streams, "пушкинский камера 1").number == "1500000001"
    assert find_stream(streams, "", number="1500000001").token == "deadbeef"
    assert find_stream(streams, "несуществующая") is None


def test_letterbox_roundtrip():
    frame = np.zeros((720, 1280, 3), np.uint8)
    lb = letterbox(frame, 640)
    assert lb.image.shape == (640, 640, 3) and lb.pad_x == 0 and lb.pad_y == 140
    box640 = (64, 140 + 36, 128, 140 + 72)          # рамка на входе сети
    x1, y1, x2, y2 = to_original(box640, lb, frame.shape)
    assert (round(x1), round(y1), round(x2), round(y2)) == (128, 72, 256, 144)


def test_count_and_levels():
    roi = roi_to_pixels([(0, 0.5), (1, 0.5), (1, 1), (0, 1)], (100, 200, 3))   # нижняя половина
    dets = [Detection("car", 0.9, (10, 20, 50, 70)),     # низ рамки y=70 -> в зоне
            Detection("car", 0.8, (60, 10, 90, 40)),     # y=40 -> вне зоны (крыша выше)
            Detection("bus", 0.7, (100, 40, 180, 99))]   # y=99 -> в зоне
    assert anchor_point(dets[0]) == (30, 70)
    res = count_in_zone(dets, roi, free_max=1, medium_max=3)
    assert res.in_zone == [True, False, True] and res.count == 2 and res.level == MEDIUM
    assert congestion_level(0, 2, 5) == FREE
    assert congestion_level(6, 2, 5) == QUEUE


def test_remove_duplicates():
    a = Detection("bus", 0.41, (309, 1, 441, 155))
    b = Detection("car", 0.37, (309, 1, 442, 156))
    c = Detection("car", 0.68, (66, 356, 233, 431))
    assert iou(a.box, b.box) > 0.9
    kept = remove_duplicates([b, c, a])
    assert [d.conf for d in kept] == [0.68, 0.41]


def test_match_detections_and_count_errors():
    target = Detection("vehicle", 1.0, (0, 0, 10, 10))
    predictions = [Detection("truck", 0.8, target.box), Detection("car", 0.9, (0, 0, 8, 10))]
    scores, matches = match_detections(predictions, [target])
    assert matches[:, 0].tolist() == [True, False]
    assert matches[:, -1].tolist() == [False, True]
    result = summarize([FrameMetrics(scores, matches, 1, 1, 2, 12)], 0.25)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["ap50"] == 1 and result["ap_0.95"] == 0.5
    assert result["count_mae"] == 1 and result["count_exact"] == 0


def test_class_accuracy_uses_only_spatial_matches_above_confidence_threshold():
    targets = [
        Detection("car", 1.0, (0, 0, 10, 10)),
        Detection("truck", 1.0, (20, 0, 30, 10)),
        Detection("bus", 1.0, (40, 0, 50, 10)),
        Detection("car", 1.0, (60, 0, 70, 10)),
    ]
    predictions = [
        Detection("car", 0.9, targets[0].box),
        Detection("bus", 0.8, targets[1].box),
        Detection("truck", 0.7, targets[1].box),
        Detection("bus", 0.1, targets[2].box),
        Detection("car", 0.6, (80, 0, 90, 10)),
    ]
    frame = measure_frame(predictions, targets, 4, 4, 5)
    result = summarize([frame], 0.25)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 2, 2)
    assert (result["class_correct"], result["class_matched"], result["accuracy"]) == (1, 2, 0.5)
    assert summarize([frame], 0.01)["accuracy"] == 2 / 3


def test_metrics_for_frames_without_predictions_or_targets():
    scores, matches = match_detections([], [])
    result = summarize([FrameMetrics(scores, matches, 0, 0, 0, 5)], 0.25)
    assert result["ap50"] is None and result["count_exact"] == 1
    assert result["accuracy"] is None
    result = summarize([FrameMetrics(scores, matches, 1, 1, 0, 5)], 0.25)
    assert result["fn"] == 1 and result["ap50"] == 0 and result["count_bias"] == -1


def test_presence_metrics_use_zone_counts_instead_of_boxes():
    target = Detection("vehicle", 1.0, (0, 0, 10, 10))
    detection = Detection("vehicle", 0.9, target.box)
    frames = [
        measure_frame([detection], [target], expected, predicted, 5)
        for expected, predicted in ((0, 0), (1, 2), (0, 1), (2, 0))
    ]
    result = summarize(frames, 0.25)
    assert result["tp"] == 4
    assert tuple(result[f"presence_{name}"] for name in ("tp", "tn", "fp", "fn")) == (1, 1, 1, 1)
    assert result["presence_accuracy"] == 0.5
    assert result["count_exact"] == 0.25


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
