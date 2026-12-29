#!/usr/bin/env python3
"""Profile separate full-frame and native-resolution inference workloads."""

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

from scrapseg.runtime.tiler import extract_tile_row, extract_tiles, snap_roi_origin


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
    parser.add_argument("--raw-out", type=Path, default=REPO_ROOT / "docs" / "headroom_raw_samples.json")
    args: argparse.Namespace = parser.parse_args()

    if args.frames <= 0 or args.warmup < 0 or args.tile_batch <= 0:
        parser.error("frames and tile-batch must be positive; warmup must be nonnegative")
    all_paths = sorted(args.images_dir.glob("*.jpg"))
    total_needed = args.frames + args.warmup
    if len(all_paths) < total_needed:
        raise ValueError(f"Need {total_needed} images in {args.images_dir}, found {len(all_paths)}")
    indices = np.linspace(0, len(all_paths) - 1, total_needed, dtype=int)
    image_paths = [all_paths[int(i)] for i in indices]
    cuda = torch.cuda.is_available()
    device = "0" if cuda else "cpu"
    device_name = torch.cuda.get_device_name(0) if cuda else "cpu"
    print(f"Loading {args.model} on {device_name}...", flush=True)
    model = YOLO(args.model)
    samples: dict[str, list[int]] = {name: [] for name in (
        "cpu_jpeg_decode", "cpu_tile_extract", "frame_640", "tile_1", "tile_row", "tiles_all"
    )}
    frame_shape: list[int] = []
    for idx, img_path in enumerate(image_paths):
        start = time.perf_counter_ns()
        frame = cv2.imread(str(img_path))
        decode = time.perf_counter_ns() - start
        if frame is None:
            raise ValueError(f"Could not decode image: {img_path}")
        height, width = frame.shape[:2]
        start = time.perf_counter_ns()
        tiles = [crop for _, crop in extract_tiles(frame, overlap_px=160)]
        row = [crop for _, crop in extract_tile_row(frame)]
        x, y = snap_roi_origin(width / 2, height / 2, width, height)
        tile = frame[y:y + 640, x:x + 640]
        extract = time.perf_counter_ns() - start
        timings: dict[str, int] = {}
        for name, inputs, batch_size in (
            ("frame_640", [frame], 1), ("tile_1", [tile], 1),
            ("tile_row", row, len(row)), ("tiles_all", tiles, args.tile_batch),
        ):
            if cuda:
                torch.cuda.synchronize()
            start = time.perf_counter_ns()
            for offset in range(0, len(inputs), batch_size):
                model.predict(inputs[offset:offset + batch_size], imgsz=640,
                              device=device, verbose=False, half=cuda)
            if cuda:
                torch.cuda.synchronize()
            timings[name] = time.perf_counter_ns() - start
        if idx < args.warmup:
            continue
        frame_shape = [width, height]
        samples["cpu_jpeg_decode"].append(decode)
        samples["cpu_tile_extract"].append(extract)
        for name, elapsed in timings.items():
            samples[name].append(elapsed)
        if (idx - args.warmup + 1) % 100 == 0:
            print(f"Measured {idx - args.warmup + 1}/{args.frames} frames", flush=True)
    raw_out = args.raw_out if args.raw_out.is_absolute() else REPO_ROOT / args.raw_out
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    raw = {"unit": "ns", "image_paths": [str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p) for p in image_paths[args.warmup:]], "samples_ns": samples}
    profile = {
        "args": {"frames": args.frames, "warmup": args.warmup, "tile_batch": args.tile_batch, "model": args.model},
        "device": device_name, "torch_version": torch.__version__, "frame_wh": frame_shape,
        "measured_frames": len(samples["frame_640"]), "tiles_per_frame": len(tiles),
        "row_tiles": len(row), "peak_vram_mb": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1) if cuda else 0.0,
        "raw_samples": str(raw_out.relative_to(REPO_ROOT)) if raw_out.is_relative_to(REPO_ROOT) else str(raw_out),
        "stages": {name: percentile_stats_ms(values) for name, values in samples.items()},
    }
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    raw_out.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(json.dumps(profile, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
