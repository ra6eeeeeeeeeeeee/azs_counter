"""Weighted fusion, box correction and agreement ranking for the AZS ensemble."""

from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics.utils.metrics import box_iou


GRID_X, GRID_Y = np.meshgrid(*(np.linspace(-0.75, 0.75, 24, dtype=np.float32),) * 2)


def merge(predictions, recipe):
    arrays = [rows[rows[:, 4] >= recipe.cutoff] for rows in predictions]
    boxes = np.concatenate(arrays)
    sources = np.repeat(np.arange(len(arrays)), [len(x) for x in arrays])
    model_weights = np.asarray(recipe.weights, dtype=np.float32)
    weighted_scores = boxes[:, 4] * model_weights[sources]
    ordered = np.argsort(-weighted_scores, kind='stable')
    coords = np.empty((len(boxes), 4), dtype=np.float32)
    weights = np.zeros(len(boxes), dtype=np.float32)
    support = np.zeros(len(boxes), dtype=np.float32)
    seen = np.zeros((len(boxes), len(arrays)), dtype=bool)
    count = 0
    for idx in ordered:
        box, score, source = boxes[idx, :4], weighted_scores[idx], sources[idx]
        current = coords[:count]
        overlap = np.maximum(0, np.minimum(current[:, 2:], box[2:]) -
                             np.maximum(current[:, :2], box[:2])).prod(axis=1)
        areas = (current[:, 2:] - current[:, :2]).prod(axis=1)
        iou = overlap / np.maximum(1e-8, areas + np.prod(box[2:] - box[:2]) - overlap)
        iou[seen[:count, source]] = 0
        best = iou.argmax() if count else -1
        if best >= 0 and iou[best] >= recipe.iou:
            coords[best] = (coords[best] * weights[best] + box * score) / (weights[best] + score)
        else:
            best = count
            coords[best] = box
            count += 1
        weights[best] += score
        support[best] += model_weights[source]
        seen[best, source] = True
    scores = (weights[:count] / support[:count]) * (support[:count] / model_weights.sum()) ** recipe.coverage
    selected = np.argsort(-scores, kind='stable')[:300]
    return np.column_stack((coords[selected], scores[selected]))

def dimensions(boxes):
    wh = np.maximum(1, boxes[:, 2:4] - boxes[:, :2])
    return (boxes[:, 2:4] + boxes[:, :2]) / 2, wh


def describe(image, shape, boxes):
    center, wh = dimensions(boxes)
    height, width = shape
    x, y = (center / np.array([width, height])).T
    logw, logh = np.log(wh / np.array([width, height])).T
    confidence = boxes[:, 4]
    geometry = np.column_stack((x, y, logw, logh, confidence, x*x, y*y, x*y,
                                logw*logw, logh*logh, x*logw, y*logh))
    profiles = []
    for (cx, cy), (w, h) in zip(center, wh):
        patch = cv2.remap(image, cx + GRID_X * w, cy + GRID_Y * h,
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        dx = cv2.Sobel(patch, cv2.CV_32F, 1, 0)[:, 1:-1]
        dy = cv2.Sobel(patch, cv2.CV_32F, 0, 1)[1:-1, :]
        gx = np.abs(dx[5:-5]).mean(axis=0)
        gy = np.abs(dy[:, 5:-5]).mean(axis=1)
        profiles.append(np.r_[gx / (gx.mean() + 10), gy / (gy.mean() + 10)])
    return geometry, np.column_stack((geometry, np.asarray(profiles).reshape(len(boxes), 44)))

def refine(frames, descriptions, model, feature_type, max_side, strength):
    means, scales, coefficients, average = model
    result = {}
    timings = []
    for name, (labels, shape, rows) in frames.items():
        start = perf_counter()
        index, features, feature_time = descriptions[name]
        output = rows.copy()
        center, wh = dimensions(rows[index])
        keep = (wh.min(axis=1) * 1920 / max(shape)) <= max_side
        features = features[feature_type][keep]
        correction = (((features - means) / scales) @ coefficients + average).clip(-0.25, 0.25)
        center = center[keep] + correction[:, :2] * strength * wh[keep]
        half = wh[keep] * np.exp(correction[:, 2:] * strength) / 2
        output[index[keep], :4] = np.column_stack((center - half, center + half))
        timings.append((perf_counter() - start) * 1000 + (feature_time if feature_type else 0))
        result[name] = (labels, shape, output)
    return result, median(timings)

def agreement(cache, frames, views):
    result = {}
    for name, (_, _, fused) in frames.items():
        boxes = torch.from_numpy(fused[:, :4])
        matches = []
        for view in views:
            source = cache[view][name]
            if len(source):
                iou = box_iou(boxes, torch.from_numpy(source[:, :4]))
                best = iou.max(dim=1).values.numpy()
            else:
                best = np.zeros(len(fused), dtype=np.float32)
            matches.append(best)
        votes = np.column_stack(matches)
        included = votes >= 0.65
        count = included.sum(axis=1)
        mean = (votes * included).sum(axis=1) / np.maximum(count, 1)
        # Exclude lone votes from the dispersion signal. Their coverage is
        # already accounted for by WBF.
        mean[count < 2] = 0.90
        strongest = np.sort(votes, axis=1)[:, -2]
        strongest[count < 2] = 0.90
        result[name] = (mean, strongest)
    return result


def rerank(frames, evidence, descriptor, exponent):
    if exponent == 0:
        return frames
    result = {}
    for name, (labels, shape, original) in frames.items():
        boxes = original.copy()
        reliability = np.clip(evidence[name][descriptor] / 0.90, 0.7, 1.15)
        boxes[:, 4] *= reliability ** exponent
        boxes[:, 4] = np.minimum(boxes[:, 4], 1)
        result[name] = (labels, shape, boxes[np.argsort(-boxes[:, 4], kind='stable')])
    return result


