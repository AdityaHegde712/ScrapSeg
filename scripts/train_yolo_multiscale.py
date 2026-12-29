"""Fine-tune the baseline on the prepared multiscale dataset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import torch
from ultralytics import YOLO

from train_yolo_baseline import build_smoke_yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data/processed/steelds_a3_multiscale/dataset.yaml'
BASE = ROOT / 'runs/segment/yolo26n_seg_a3_baseline/weights/last.pt'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--name')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this benchmark training run')
    name = 'yolo26n_seg_a3_multiscale_smoke' if args.smoke else 'yolo26n_seg_a3_multiscale'
    name = args.name or name
    run_dir = ROOT / 'runs/segment' / name
    if run_dir.exists():
        raise FileExistsError(f'Refusing to overwrite {run_dir}')
    dataset = build_smoke_yaml(DATA, ROOT / 'runs' / 'multiscale_smoke_data', limit=32) if args.smoke else DATA
    epochs = args.epochs
    params = {'epochs': epochs, 'imgsz': 640, 'batch': args.batch, 'optimizer': 'MuSGD',
              'lr0': 0.001, 'cos_lr': True, 'amp': True, 'seed': 42, 'workers': 4}
    if args.smoke:
        params.update({'mosaic': 0.0, 'scale': 0.0, 'fliplr': 0.0})
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    results = YOLO(str(BASE)).train(data=str(dataset), task='segment', device='0',
                                   project=str(ROOT / 'runs/segment'), name=name,
                                   exist_ok=False, **params)
    elapsed = time.perf_counter() - start
    checkpoint = Path(results.save_dir) / 'weights/last.pt'
    with (Path(results.save_dir) / 'results.csv').open(newline='', encoding='utf-8') as stream:
        history = list(csv.DictReader(stream))
    summary = {'mode': name, 'elapsed_s': elapsed, 'checkpoint': str(checkpoint),
               'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
               'hyperparameters': params, 'peak_vram_mb': torch.cuda.max_memory_allocated() / 1048576,
               'dataset_manifest': json.loads((DATA.parent / 'manifest.json').read_text(encoding='utf-8')),
               'history': history}
    output = Path(results.save_dir) / 'training_summary.json'
    output.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Summary saved to {output}; elapsed={elapsed:.1f}s; sha256={summary["checkpoint_sha256"]}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
