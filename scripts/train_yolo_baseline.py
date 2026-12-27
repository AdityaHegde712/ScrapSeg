#!/usr/bin/env python3
"""Train YOLO26n-seg baseline on paired, clipped SteelDS a3 (RTX 5060 GPU).

Follows ml-engineer standards:
- Supports mandatory --smoke run (reduced subset) before full training.
- Uses recommended YOLO26 hyperparameters (MuSGD, cos_lr, amp, imgsz=640).
- Seeds RNGs explicitly and writes a structured JSON summary of metrics & VRAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from ultralytics import YOLO


REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DATA_YAML: Path = REPO_ROOT / "data" / "processed" / "steelds_a3" / "steelds_a3.yaml"
DEFAULT_RUNS_DIR: Path = REPO_ROOT / "runs" / "segment"
DEFAULT_SUMMARY_OUT: Path = REPO_ROOT / "docs" / "yolo_baseline_summary.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_smoke_yaml(data_yaml: Path, smoke_dir: Path, limit: int = 32) -> Path:
    src_root: Path = data_yaml.parent
    smoke_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        images_dir: Path = src_root / split / "images"
        image_list: list[Path] = sorted(images_dir.glob("*.jpg"))[:limit]
        list_file: Path = smoke_dir / f"{split}.txt"
        list_file.write_text("\n".join(p.resolve().as_posix() for p in image_list) + "\n", encoding="utf-8")

    smoke_yaml: Path = smoke_dir / "smoke.yaml"
    smoke_yaml.write_text(
        f"path: {smoke_dir.resolve().as_posix()}\n"
        f"train: {(smoke_dir / 'train.txt').resolve().as_posix()}\n"
        f"val: {(smoke_dir / 'val.txt').resolve().as_posix()}\n"
        "names:\n"
        "  0: steel\n"
        "  1: copper\n",
        encoding="utf-8",
    )
    return smoke_yaml


def main() -> int:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Train YOLO26n-seg baseline on SteelDS a3."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--model", type=str, default="yolo26n-seg.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--optimizer", type=str, default="MuSGD")
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", type=str, default="yolo26n_seg_a3_baseline")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_OUT)
    args: argparse.Namespace = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    set_seed(args.seed)
    device: str = "0" if torch.cuda.is_available() else "cpu"
    device_name: str = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    run_data: Path = args.data
    run_epochs: int = args.epochs
    run_name: str = args.name
    if args.smoke:
        run_data = build_smoke_yaml(args.data, REPO_ROOT / "scratch" / "smoke_a3", limit=32)
        run_epochs = 2
        run_name = f"{args.name}_smoke"

    print(
        f"Starting {'SMOKE' if args.smoke else 'FULL'} training: model={args.model} "
        f"epochs={run_epochs} batch={args.batch} imgsz={args.imgsz} "
        f"optimizer={args.optimizer} device={device_name}",
        flush=True,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    t0: float = time.perf_counter()
    model: YOLO = YOLO(args.model)
    results = model.train(
        data=str(run_data),
        task="segment",
        epochs=run_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer=args.optimizer,
        lr0=args.lr0,
        cos_lr=True,
        amp=True,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
        device=device,
        project=str(DEFAULT_RUNS_DIR),
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    elapsed_s: float = round(time.perf_counter() - t0, 2)
    peak_vram_mb: float = (
        round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    save_dir: Path = Path(results.save_dir)
    best_pt: Path = save_dir / "weights" / "best.pt"
    summary: dict[str, object] = {
        "mode": "smoke" if args.smoke else "full",
        "device": device_name,
        "torch_version": torch.__version__,
        "model_init": args.model,
        "hyperparameters": {
            "epochs": run_epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "optimizer": args.optimizer,
            "lr0": args.lr0,
            "cos_lr": True,
            "amp": True,
            "seed": args.seed,
            "patience": args.patience,
        },
        "elapsed_s": elapsed_s,
        "peak_vram_mb": peak_vram_mb,
        "best_checkpoint": best_pt.relative_to(REPO_ROOT).as_posix() if best_pt.exists() else None,
        "best_checkpoint_sha256": sha256_file(best_pt) if best_pt.exists() else None,
        "metrics": {
            key: round(float(val), 5)
            for key, val in (results.results_dict or {}).items()
            if isinstance(val, (int, float))
        },
    }

    out_path: Path = (
        REPO_ROOT / "scratch" / "yolo_smoke_summary.json" if args.smoke else args.summary_out
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary written to {out_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
