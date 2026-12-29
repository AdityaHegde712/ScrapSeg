"""Build a mixed full-frame and native-resolution SteelDS a3 dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from scrapseg.data.prep_steelds_yolo import convert_label_file, link_or_copy
from scrapseg.runtime.tiler import extract_tiles


def sample(paths: list[Path], count: int) -> list[Path]:
    if count <= 0 or count > len(paths):
        raise ValueError(f'Cannot sample {count} images from {len(paths)}')
    return [paths[int(i)] for i in np.linspace(0, len(paths) - 1, count, dtype=int)]


def crop_labels(label_path: Path, width: int, height: int,
                x: int, y: int, size: int = 640, min_area: float = 36.0) -> list[str]:
    lines: list[str] = []
    for line in label_path.read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if len(parts) < 7 or (len(parts) - 1) % 2 or parts[0] not in ('1', '2'):
            continue
        points = np.array([float(v) for v in parts[1:]], dtype=np.float64).reshape(-1, 2)
        points = np.clip(points, 0, 1) * [width, height] - [x, y]
        if (points[:, 0].max() < 0 or points[:, 1].max() < 0 or
                points[:, 0].min() >= size or points[:, 1].min() >= size):
            continue
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if len(contour) < 3 or cv2.contourArea(contour) < min_area:
                continue
            coords = np.clip(contour.reshape(-1, 2) / size, 0, 1).flatten()
            lines.append(f"{int(parts[0]) - 1} " + ' '.join(f'{v:.6f}' for v in coords))
    return lines


def paired(split: str) -> list[Path]:
    directory = ROOT / 'data' / 'steelds' / 'a3' / split
    return [p for p in sorted((directory / 'images').glob('*.jpg'))
            if (directory / 'labels' / (p.stem + '.txt')).exists()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed/steelds_a3_multiscale')
    parser.add_argument('--crop-frames', type=int, default=400)
    parser.add_argument('--full-frames', type=int, default=600)
    parser.add_argument('--val-frames', type=int, default=50)
    parser.add_argument('--crops-per-frame', type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for split in ('train', 'val'):
        for kind in ('images', 'labels'):
            (args.out / split / kind).mkdir(parents=True)
    training = paired('train')
    manifest: dict[str, object] = {'train_full_sources': [], 'train_crop_sources': [],
                                   'val_sources': [], 'crops_foreground': 0,
                                   'crops_background': 0, 'min_area_px': 36,
                                   'class_mapping': {'1': 0, '2': 1}}
    for split, selected in [('train', sample(training, args.full_frames)),
                            ('val', sample(paired('val'), args.val_frames))]:
        for image in selected:
            stem = 'full_' + image.stem
            label = image.parent.parent / 'labels' / (image.stem + '.txt')
            link_or_copy(image, args.out / split / 'images' / (stem + '.jpg'))
            convert_label_file(label, args.out / split / 'labels' / (stem + '.txt'))
            manifest['train_full_sources' if split == 'train' else 'val_sources'].append(image.name)
    for index, image in enumerate(sample(training, args.crop_frames)):
        frame = cv2.imread(str(image))
        if frame is None:
            raise ValueError(f'Cannot decode {image}')
        height, width = frame.shape[:2]
        label = image.parent.parent / 'labels' / (image.stem + '.txt')
        foreground = []
        background = []
        for spec, crop in extract_tiles(frame, overlap_px=160):
            labels = crop_labels(label, width, height, spec.x0, spec.y0)
            (foreground if labels else background).append((spec, crop, labels))
        # Rotate spatial selection so samples cover the frame across the sequence.
        shift = index % max(1, len(foreground))
        foreground = foreground[shift:] + foreground[:shift]
        chosen = foreground[:args.crops_per_frame]
        if background and index % 10 == 0:
            chosen.append(background[index % len(background)])
        for spec, crop, labels in chosen:
            stem = f'crop_{image.stem}_{spec.x0}_{spec.y0}'
            if not cv2.imwrite(str(args.out / 'train/images' / (stem + '.jpg')), crop):
                raise OSError(f'Could not write crop {stem}')
            (args.out / 'train/labels' / (stem + '.txt')).write_text('\n'.join(labels) + ('\n' if labels else ''), encoding='utf-8')
            key = 'crops_foreground' if labels else 'crops_background'
            manifest[key] += 1
        manifest['train_crop_sources'].append(image.name)
        if (index + 1) % 50 == 0:
            print(f'Prepared {index + 1}/{args.crop_frames} crop frames', flush=True)
    (args.out / 'dataset.yaml').write_text(f"path: {args.out.resolve().as_posix()}\ntrain: train/images\nval: val/images\nnames:\n  0: steel\n  1: copper\n", encoding='utf-8')
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({k: len(v) if isinstance(v, list) else v for k, v in manifest.items()}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
