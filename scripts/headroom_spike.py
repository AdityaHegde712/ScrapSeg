#!/usr/bin/env python3
"""Week-1 full-path headroom spike on RTX 5060 Laptop GPU.

Times every stage on real SteelDS a3/val 3680x2160 frames:
1. CPU JPEG decode (cv2.imread)
2. CPU resize to 640x640
3. GPU inference: YOLO26n-seg at 640x640
4. Native-resolution tiling (640x640 tiles, 64 px overlap) batched GPU inference
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.runtime.tiler import extract_tiles


REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_VAL_IMAGES: Path = REPO_ROOT / "data" / "steelds" / "a3" / "val" / "images"
DEFAULT_OUT: Path = REPO_ROOT / "docs" / "headroom_profile.json"


def percentile_stats_ms(samples_ns: list[int]) -> dict[str, float]:
    arr_ms: np.ndarray = np.array(samples_ns, dtype=np.float64) / 1_000_000.0
    return {
        "mean_ms": round(float(arr_ms.mean()), 3),
        "p50_ms": round(float(np.percentile(arr_ms, 50)), 3),
        "p95_ms": round(float(np.percentile(arr_ms, 95)), 3),
        "p99_ms": round(float(np.percentile(arr_ms, 99)), 3),
    }


def main() -> int:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Profile full-path SteelDS latency on local GPU."
    )
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_VAL_IMAGES)
    parser.add_argument("--model", type=str, default="yolo26n-seg.pt")
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--tile-batch", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args: argparse.Namespace = parser.parse_args()

    all_paths: list[Path] = sorted(args.images_dir.glob("*.jpg"))
    total_needed: int = args.frames + args.warmup
    if len(all_paths) < args.warmup + 1:
        raise FileNotFoundError(f"Not enough images in {args.images_dir}")

    # Sample evenly across the split to avoid empty belt start frames.
    indices: np.ndarray = np.linspace(0, len(all_paths) - 1, min(total_needed, len(all_paths)), dtype=int)
    image_paths: list[Path] = [all_paths[int(i)] for i in indices]

    device: str = "0" if torch.cuda.is_available() else "cpu"
    device_name: str = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device_name}...", flush=True)
    model: YOLO = YOLO(args.model)

    decode_ns: list[int] = []
    infer_640_ns: list[int] = []
    total_640_ns: list[int] = []
    tile_extract_ns: list[int] = []
    infer_tiled_ns: list[int] = []
    tile_count: int = 0
    frame_shape: list[int] = []

    for idx, img_path in enumerate(image_paths):
        t0: int = time.perf_counter_ns()
        frame: np.ndarray | None = cv2.imread(str(img_path))
        t1: int = time.perf_counter_ns()
        if frame is None:
            continue

        # Preserve aspect ratio to match Ultralytics training/validation input.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t3: int = time.perf_counter_ns()
        _ = model.predict(frame, imgsz=640, device=device, verbose=False, half=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t4: int = time.perf_counter_ns()

        t5: int = time.perf_counter_ns()
        tiles_with_specs = extract_tiles(frame, tile_size=640, overlap_px=64)
        tiles: list[np.ndarray] = [crop for _, crop in tiles_with_specs]
        t6: int = time.perf_counter_ns()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t7: int = time.perf_counter_ns()
        for start in range(0, len(tiles), args.tile_batch):
            batch: list[np.ndarray] = tiles[start : start + args.tile_batch]
            _ = model.predict(batch, imgsz=640, device=device, verbose=False, half=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t8: int = time.perf_counter_ns()

        if idx < args.warmup:
            continue

        frame_shape = [int(frame.shape[1]), int(frame.shape[0])]
        tile_count = len(tiles)
        decode_ns.append(t1 - t0)
        infer_640_ns.append(t4 - t3)
        total_640_ns.append((t1 - t0) + (t4 - t3))
        tile_extract_ns.append(t6 - t5)
        infer_tiled_ns.append(t8 - t7)

    peak_vram_mb: float = (
        round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    profile: dict[str, object] = {
        "args": {
            "frames": args.frames,
            "warmup": args.warmup,
            "tile_batch": args.tile_batch,
            "model": args.model,
        },
        "device": device_name,
        "torch_version": torch.__version__,
        "model": args.model,
        "frame_wh": frame_shape,
        "measured_frames": len(decode_ns),
        "tiles_per_frame": tile_count,
        "tile_batch_size": args.tile_batch,
        "peak_vram_mb": peak_vram_mb,
        "stages": {
            "cpu_jpeg_decode": percentile_stats_ms(decode_ns),
            "gpu_infer_640_fp16": percentile_stats_ms(infer_640_ns),
            "end_to_end_640_frame": percentile_stats_ms(total_640_ns),
            "cpu_tile_extract": percentile_stats_ms(tile_extract_ns),
            "gpu_infer_all_tiles_fp16": percentile_stats_ms(infer_tiled_ns),
        },
        "budgets": {
            "20fps_budget_ms": 50.0,
            "100fps_budget_ms": 10.0,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(json.dumps(profile, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
