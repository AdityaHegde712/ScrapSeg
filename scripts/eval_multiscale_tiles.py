"""Evaluate baseline and multiscale models on the same 50 validation frames."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from scrapseg.runtime.tiler import TileDetection, extract_tiles, overlap_smaller_area

THRESHOLDS = (0.25, 0.35, 0.50)


def area(box: tuple[float, ...]) -> float:
    return max(0., box[2] - box[0]) * max(0., box[3] - box[1])


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    intersection = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.


def labels(path: Path, width: int, height: int) -> list[tuple[int, tuple[float, ...]]]:
    result = []
    for line in path.read_text(encoding='utf-8').splitlines():
        fields = line.split()
        if len(fields) < 7 or fields[0] not in ('1', '2'):
            continue
        points = np.clip(np.array([float(x) for x in fields[1:]]).reshape(-1, 2), 0, 1) * [width, height]
        result.append((int(fields[0]) - 1, (float(points[:, 0].min()), float(points[:, 1].min()),
                                             float(points[:, 0].max()), float(points[:, 1].max()))))
    return result


def infer(model: YOLO, frame: np.ndarray) -> tuple[list[dict], list[dict]]:
    full = model.predict(frame, imgsz=640, device='0', half=True, conf=0.1, verbose=False)[0]
    def convert(result: object, x: int, y: int, tile: object = None) -> list[dict]:
        if result.boxes is None or result.masks is None:
            return []
        found = []
        for box, polygon in zip(result.boxes, result.masks.xy, strict=True):
            coords = box.xyxy[0].tolist()
            bbox = (coords[0]+x, coords[1]+y, coords[2]+x, coords[3]+y)
            found.append({'bbox': bbox, 'confidence': float(box.conf.item()),
                          'class_id': int(box.cls.item()), 'polygon': polygon + [x, y], 'tile': tile})
        return found
    full_results = convert(full, 0, 0)
    tiles = extract_tiles(frame, overlap_px=160)
    tiled = []
    for offset in range(0, len(tiles), 8):
        batch = tiles[offset:offset+8]
        for (spec, _), prediction in zip(batch, model.predict([image for _, image in batch], imgsz=640,
                device='0', half=True, conf=0.1, verbose=False), strict=True):
            tiled.extend(convert(prediction, spec.x0, spec.y0, spec))
    return full_results, tiled


def merged(detections: list[dict], agnostic: bool) -> list[dict]:
    parents = list(range(len(detections)))
    def root(i: int) -> int:
        while parents[i] != i:
            i = parents[i]
        return i
    for i, a in enumerate(detections):
        for j in range(i + 1, len(detections)):
            b = detections[j]
            if a['tile'].crop_key == b['tile'].crop_key or (not agnostic and a['class_id'] != b['class_id']):
                continue
            da = TileDetection(a['bbox'], a['confidence'], a['class_id'], a['tile'])
            db = TileDetection(b['bbox'], b['confidence'], b['class_id'], b['tile'])
            if overlap_smaller_area(da, db) >= 0.8:
                parents[root(j)] = root(i)
    groups: dict[int, list[dict]] = {}
    for i, detection in enumerate(detections):
        groups.setdefault(root(i), []).append(detection)
    result = []
    for group in groups.values():
        best = max(group, key=lambda item: item['confidence'])
        boxes = [item['bbox'] for item in group]
        result.append({'bbox': (min(b[0] for b in boxes), min(b[1] for b in boxes),
                                max(b[2] for b in boxes), max(b[3] for b in boxes)),
                       'confidence': best['confidence'], 'class_id': best['class_id'],
                       'polygons': [item['polygon'] for item in group]})
    return result


def score(predictions: list[dict], truth: list[tuple[int, tuple[float, ...]]]) -> dict[str, int]:
    used = set()
    tp = flips = steel_to_copper = 0
    for pred in sorted(predictions, key=lambda item: item['confidence'], reverse=True):
        candidates = [(iou(pred['bbox'], box), i, cls) for i, (cls, box) in enumerate(truth) if i not in used]
        if not candidates:
            continue
        value, index, cls = max(candidates)
        if value < 0.5:
            continue
        used.add(index)
        if pred['class_id'] == cls:
            tp += 1
        else:
            flips += 1
            steel_to_copper += int(cls == 0 and pred['class_id'] == 1)
    return {'tp': tp, 'fp': len(predictions)-tp, 'fn': len(truth)-tp,
            'class_flips': flips, 'steel_to_copper': steel_to_copper}


def overlay(frame: np.ndarray, full: list[dict], tiles: list[dict], path: Path) -> None:
    panels = []
    for title, detections in (('frame_640', full), ('tiles_all class-agnostic', tiles)):
        canvas = frame.copy()
        for detection in detections:
            color = (0, 180, 255) if detection['class_id'] else (80, 220, 80)
            polygons = detection.get('polygons', [detection.get('polygon')])
            for polygon in polygons:
                if polygon is not None and len(polygon) >= 3:
                    cv2.polylines(canvas, [np.rint(polygon).astype(np.int32)], True, color, 3)
            x1, y1, x2, y2 = map(int, detection['bbox'])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        panel = cv2.resize(canvas, (1280, 720))
        cv2.putText(panel, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        panels.append(panel)
    if not cv2.imwrite(str(path), np.hstack(panels)):
        raise OSError(f'Failed to write {path}')


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    directory = ROOT / 'data/steelds/a3/val'
    images = [p for p in sorted((directory / 'images').glob('*.jpg')) if (directory / 'labels' / (p.stem + '.txt')).exists()]
    images = [images[int(i)] for i in np.linspace(0, len(images)-1, 50, dtype=int)]
    models = {'baseline': ROOT / 'runs/segment/yolo26n_seg_a3_baseline/weights/last.pt',
              'multiscale': ROOT / 'runs/segment/yolo26n_seg_a3_multiscale/weights/last.pt'}
    summary: dict = {'frames': [p.name for p in images], 'iou': 0.5,
                     'checkpoint_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in models.items()},
                     'issue_11_reference': {'frame_640@0.25': {'precision': 0.908, 'recall': 0.933, 'class_flips': 45},
                                            'frame_640@0.35': {'precision': 0.935, 'recall': 0.924, 'class_flips': 40},
                                            'frame_640@0.50': {'precision': 0.959, 'recall': 0.888, 'class_flips': 34},
                                            'tiles_all@0.35': {'precision': 0.161, 'recall': 0.310, 'class_flips': 616},
                                            'tiles_all@0.50': {'precision': 0.163, 'recall': 0.251, 'class_flips': 539}},
                     'reference_caveat': 'Issue #11 reference uses its own matching and frame selection; direct comparability is not established.',
                     'matching': 'confidence-ordered greedy box IoU, class-agnostic; wrong class counts FP and FN',
                     'caveat': 'Validation frames were used for epoch monitoring; not independent held-out evaluation.',
                     'results': {}}
    viz = ROOT / 'runs/segment/yolo26n_seg_a3_multiscale/viz'
    viz.mkdir(parents=True, exist_ok=True)
    for model_name, path in models.items():
        model = YOLO(str(path))
        totals = {f'{mode}@{threshold}': {'tp': 0, 'fp': 0, 'fn': 0, 'class_flips': 0, 'steel_to_copper': 0}
                  for mode in ('frame_640', 'tiles_class_aware', 'tiles_class_agnostic') for threshold in THRESHOLDS}
        for index, image in enumerate(images):
            frame = cv2.imread(str(image))
            if frame is None:
                raise ValueError(f'Cannot read {image}')
            truth = labels(directory / 'labels' / (image.stem + '.txt'), frame.shape[1], frame.shape[0])
            full, tiles = infer(model, frame)
            for threshold in THRESHOLDS:
                selected_full = [d for d in full if d['confidence'] >= threshold]
                selected_tiles = [d for d in tiles if d['confidence'] >= threshold]
                for mode, preds in [('frame_640', selected_full), ('tiles_class_aware', merged(selected_tiles, False)),
                                    ('tiles_class_agnostic', merged(selected_tiles, True))]:
                    values = score(preds, truth)
                    for key, value in values.items():
                        totals[f'{mode}@{threshold}'][key] += value
                if model_name == 'multiscale' and threshold == 0.35 and index in (12, 24, 36):
                    overlay(frame, selected_full, merged(selected_tiles, True), viz / f'{image.stem}.png')
            if (index + 1) % 10 == 0:
                print(f'{model_name}: {index + 1}/50', flush=True)
        for values in totals.values():
            values['precision'] = values['tp'] / (values['tp'] + values['fp']) if values['tp'] + values['fp'] else 0
            values['recall'] = values['tp'] / (values['tp'] + values['fn']) if values['tp'] + values['fn'] else 0
        summary['results'][model_name] = totals
    out = ROOT / 'docs/multiscale_eval_summary.json'
    out.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Saved {out}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
