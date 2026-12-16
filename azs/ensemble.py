"""Reproduce the selected AZS ensemble with the Ultralytics detection validator."""

from dataclasses import dataclass
import gc
from math import ceil
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils.metrics import box_iou
import yaml

from . import ensemble_post as post
from .config import AZS_V3_DIR
from .detector import Detection


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / 'datasets/AZS_Dataset.v3_vehicle_no_zaki'
MODEL_DIR = ROOT / AZS_V3_DIR
REFINER = MODEL_DIR / 'refiner.npz'
WEIGHTS = {key: MODEL_DIR / run / 'weights' / 'best.pt' for key, run in {
    'base': 'azs_v3_vehicle_1920',
    'hard': 'azs_v3_vehicle_yolo26s_1920_hard_example_mining',
    'medium': 'azs_v3_no_zaki_yolo26m_1920',
    'roi': 'azs_no_zaki_m_roi_crops',
}.items()}
HARD = ('hard', 1920, 'original')
HARD_FLIP = ('hard', 1920, 'flip')
HARD_SHIFT = ('hard', 1920, 'shift')
AGREEMENT_VIEWS = (HARD, HARD_FLIP, ('base', 1600, 'original'), ('base', 2560, 'original'), HARD_SHIFT)
MODEL_NAME = "Ансамбль AZS"
CAPTURE_CONF = 0.001
NMS_IOU = 0.70
MAX_DET = 300


@dataclass(frozen=True)
class Recipe:
    views: tuple = (HARD, HARD_FLIP, ('medium', 1920, 'original'), ('medium', 1920, 'flip'),
                    HARD_SHIFT, ('medium', 2048, 'original'), ('medium', 2048, 'flip'),
                    ('roi', 1920, 'original'))
    weights: tuple = (1.0,) * 7 + (0.5,)
    iou: float = 0.75
    cutoff: float = CAPTURE_CONF
    coverage: float = 1.5


def transform_image(image, transform):
    if transform == 'flip':
        return image.flip(-1)
    if transform == 'shift':
        image = image.roll(shifts=(-4, -6), dims=(-2, -1))
        image[..., -6:] = 114 / 255
        image[..., -4:, :] = 114 / 255
    return image


def undo_transform(boxes, width, transform):
    boxes = boxes.clone()
    if transform == 'flip':
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    elif transform == 'shift':
        boxes -= boxes.new_tensor([-6, -4, -6, -4])
    return boxes


class Capture(DetectionValidator):
    def __init__(self, transform, **kwargs):
        super().__init__(**kwargs)
        self.transform = transform
        self.frames = {}

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        batch['img'] = transform_image(batch['img'], self.transform)
        return batch

    def update_metrics(self, preds, batch):
        for index, pred in enumerate(preds):
            sample = self._prepare_batch(index, batch)
            boxes = undo_transform(pred['bboxes'], sample['imgsz'][1], self.transform)
            (gy, gx), (px, py) = sample['ratio_pad']
            gain = np.array([gx, gy, gx, gy], dtype=np.float32)
            pad = np.array([px, py, px, py], dtype=np.float32)
            labels = (sample['bboxes'].cpu().numpy() - pad) / gain
            boxes_px = (boxes.cpu().numpy() - pad) / gain
            scores = pred['conf'].cpu().numpy()
            self.frames[Path(sample['im_file']).name] = (
                labels, sample['ori_shape'], np.column_stack((boxes_px, scores))
            )
            preds[index] = dict(pred, bboxes=boxes)
        super().update_metrics(preds, batch)


def prepare_data(directory, images, labels, label_names):
    image_dir = directory / 'images'
    label_dir = directory / 'labels'
    image_dir.mkdir()
    label_dir.mkdir()
    for path in images:
        destination = image_dir / path.name
        try:
            os.link(path.resolve(), destination)
        except OSError:
            shutil.copyfile(path, destination)
        lines = (labels / f'{path.stem}.txt').read_text(encoding='utf-8-sig').splitlines()
        boxes = []
        for line in lines:
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5 or int(fields[0]) not in label_names:
                raise ValueError(f'Некорректная рамка в {path.stem}.txt: {line}')
            boxes.append(' '.join(('0', *fields[1:])))
        (label_dir / f'{path.stem}.txt').write_text('\n'.join(boxes), encoding='utf-8')
    data = directory / 'data.yaml'
    data.write_text(yaml.safe_dump({'path': directory.as_posix(), 'train': 'images',
                                    'val': 'images', 'names': ['vehicle']}), encoding='utf-8')
    return data


def capture(view, data, device):
    key, size, transform = view
    runner = None

    def validator(**kwargs):
        nonlocal runner
        runner = Capture(transform, **kwargs)
        return runner

    model = YOLO(WEIGHTS[key])
    metrics = model.val(validator=validator, data=str(data), split='val', imgsz=size,
                        batch=1, device=device, workers=0, single_cls=True,
                        iou=NMS_IOU, nms=None, plots=False, verbose=False, conf=CAPTURE_CONF,
                        max_det=MAX_DET,
                        project=str(data.parent), name='validation', exist_ok=True)
    return runner.frames, sum(metrics.speed.values())


def load_refiner():
    with np.load(REFINER) as saved:
        weights = tuple(saved[key] for key in ('means', 'scales', 'coefficients', 'average'))
        return weights, int(saved['feature_type']), int(saved['max_side']), float(saved['strength'])


def fuse_frame(views, gray, recipe, refiner):
    name = 'frame'
    boxes = post.merge([views[view] for view in recipe.views], recipe)
    shape = gray.shape
    frames = {name: (None, shape, boxes)}
    evidence = post.agreement({view: {name: rows} for view, rows in views.items()}, frames, AGREEMENT_VIEWS)
    index = np.flatnonzero(boxes[:, 4] >= 0.02)
    descriptions = {name: (index, post.describe(gray, shape, boxes[index]), 0)}
    corrected, _ = post.refine(frames, descriptions, *refiner)
    return post.rerank(corrected, evidence, 0, 0.5)[name][2]


def validation_input(frame, size, stride):
    """Resize and center-pad the frame as Ultralytics does for rectangular val batches of one."""
    h, w = frame.shape[:2]
    ratio = size / max(h, w)
    resized_h, resized_w = min(ceil(h * ratio), size), min(ceil(w * ratio), size)
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR) if ratio != 1 else frame
    padded_h = ceil((h / max(h, w) * size) / stride + 0.5) * stride
    padded_w = ceil((w / max(h, w) * size) / stride + 0.5) * stride
    dh, dw = padded_h - resized_h, padded_w - resized_w
    top, left = dh // 2, dw // 2
    image = cv2.copyMakeBorder(resized, top, dh - top, left, dw - left,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    gain = np.array([resized_w / w, resized_h / h] * 2, dtype=np.float32)
    return np.ascontiguousarray(image.transpose(2, 0, 1)[::-1]), gain, np.array([left, top] * 2, np.float32)


class EnsembleDetector:
    """Persistent in-memory detector for live frames and local images."""

    def __init__(self, device=None):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        self.recipe = Recipe()
        self.views = tuple(dict.fromkeys((*self.recipe.views, *AGREEMENT_VIEWS)))
        self.refiner = load_refiner()
        self.models = {}
        self.validator = DetectionValidator(save_dir=ROOT, args={
            'task': 'detect', 'single_cls': True, 'conf': CAPTURE_CONF, 'iou': NMS_IOU, 'max_det': MAX_DET,
        })
        for key, path in WEIGHTS.items():
            native = YOLO(path).model
            backend = AutoBackend(model=native, device=device, fp16=False, end2end=False, verbose=False).eval()
            if backend.end2end:
                backend.model.set_head_attr(max_det=MAX_DET, agnostic_nms=False)
            self.models[key] = backend

    @torch.inference_mode()
    def boxes(self, frame, gray=None):
        tensors = {}
        predictions = {}
        for view in self.views:
            key, size, transform = view
            model = self.models[key]
            input_key = size, model.stride
            if input_key not in tensors:
                rgb, gain, pad = validation_input(frame, size, model.stride)
                tensor = torch.from_numpy(rgb).to(model.device).float().unsqueeze(0) / 255
                tensors[input_key] = tensor, gain, pad
            tensor, gain, pad = tensors[input_key]
            self.validator.nc = len(model.names)
            self.validator.end2end = model.end2end
            result = self.validator.postprocess(model(transform_image(tensor, transform)))[0]
            boxes = undo_transform(result['bboxes'], tensor.shape[-1], transform).cpu().numpy()
            predictions[view] = np.column_stack(((boxes - pad) / gain, result['conf'].cpu().numpy()))
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return fuse_frame(predictions, gray, self.recipe, self.refiner)

    def detect(self, frame, conf=.25, *, gray=None):
        rows = self.boxes(frame, gray)
        return [Detection('vehicle', float(row[4]), tuple(map(float, row[:4])))
                for row in rows if row[4] >= conf]


def predict(images, labels, label_names, device):
    recipe = Recipe()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cache = {}
    with TemporaryDirectory(prefix='azs_ensemble_') as temporary:
        directory = Path(temporary)
        data = prepare_data(directory, images, labels, label_names)
        for view in dict.fromkeys((*recipe.views, *AGREEMENT_VIEWS)):
            cache[view] = capture(view, data, device)
            gc.collect()
            torch.cuda.empty_cache()
        expected = {path.name for path in images}
        if any(set(frames) != expected for frames, _ in cache.values()):
            raise ValueError('Валидатор пропустил часть кадров или разметки.')

        frames, runtimes = {}, {}
        inference_ms = sum(cache[view][1] for view in cache)
        refiner = load_refiner()
        for name, (truth, shape, _) in cache[HARD][0].items():
            start = perf_counter()
            gray_path = directory / 'images' / name
            gray = cv2.imdecode(np.fromfile(gray_path, np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise OSError(gray_path)
            boxes = fuse_frame({view: data[0][name][2] for view, data in cache.items()},
                               gray, recipe, refiner)
            frames[name] = (truth, shape, boxes)
            runtimes[name] = inference_ms + (perf_counter() - start) * 1000
    return frames, runtimes


def match_ap(matcher, labels, boxes):
    if not len(labels) or not len(boxes):
        return np.zeros((len(boxes), len(matcher.iouv)), dtype=bool)
    overlap = box_iou(torch.from_numpy(labels), torch.from_numpy(boxes[:, :4]))
    return matcher.match_predictions(torch.zeros(len(boxes)), torch.zeros(len(labels)), overlap).numpy()
