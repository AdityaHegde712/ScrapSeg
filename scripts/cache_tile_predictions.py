"""Cache unmerged predictions for every crop in the shared native-resolution grid."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import cv2
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from scrapseg.runtime.tiler import extract_tiles


def predictions(result: object) -> list[dict[str, object]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    if result.masks is None or len(result.masks.xy) != len(boxes):
        raise ValueError("Segmentation masks do not match detection boxes")
    return [
        {"class_id": int(box.cls.item()), "confidence": float(box.conf.item()),
         "bbox_xyxy": [round(float(value), 2) for value in box.xyxy[0]],
         "polygon_xy": [[round(float(value), 2) for value in point] for point in polygon]}
        for box, polygon in zip(boxes, result.masks.xy, strict=True)
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=REPO_ROOT / "data/steelds/a3/val/images")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "runs/segment/yolo26n_seg_a3_baseline/weights/last.pt")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--confidence", type=float, default=0.1)
    parser.add_argument("--frame-640", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.frames is not None and args.frames <= 0:
        parser.error("--frames must be positive")
    if args.batch_size <= 0 or not 0 <= args.confidence <= 1:
        parser.error("--batch-size must be positive and --confidence must be between 0 and 1")
    images = sorted(args.images_dir.glob("*.jpg"))
    if not images or (args.frames is not None and len(images) < args.frames):
        raise ValueError(f"Insufficient JPEG images in {args.images_dir}")
    images = images[:args.frames]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.out_dir or REPO_ROOT / "runs" / "predictions" / run_id
    out.mkdir(parents=True, exist_ok=False)
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.model))
    metadata = {"schema_version": 1, "model": str(args.model),
                "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
                "images_dir": str(args.images_dir), "frames": len(images),
                "tile_size": 640, "step_px": 160, "batch_size": args.batch_size,
                "confidence": args.confidence, "coordinate_decimals": 2, "device": device,
                "include_frame_640": args.frame_640,
                "coordinate_system": "crop-local pixels; bbox xyxy, polygon xy",
                "score_semantics": "confidence for predicted class; full class vector unavailable"}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for index, image_path in enumerate(images):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Unable to decode {image_path}")
        tiles = extract_tiles(frame, tile_size=640, overlap_px=480)
        crop_results: dict[str, object] = {}
        for offset in range(0, len(tiles), args.batch_size):
            batch = tiles[offset:offset + args.batch_size]
            results = model.predict([crop for _, crop in batch], imgsz=640, device=device,
                                    half=device != "cpu", conf=args.confidence, verbose=False)
            for (spec, _), result in zip(batch, results, strict=True):
                x, y = spec.crop_key
                crop_results[f"{x},{y}"] = {"x0": x, "y0": y,
                                          "detections": predictions(result)}
        payload: dict[str, object] = {"image": image_path.name,
                                     "frame_wh": [frame.shape[1], frame.shape[0]],
                                     "crops": crop_results}
        if args.frame_640:
            result = model.predict(frame, imgsz=640, device=device, half=device != "cpu",
                                   conf=args.confidence, verbose=False)[0]
            payload["frame_640"] = predictions(result)
        (out / f"{index:06d}.json").write_text(json.dumps(payload), encoding="utf-8")
        print(f"{index + 1}/{len(images)}: {image_path.name}, {len(crop_results)} crops", flush=True)
    print(f"Saved to {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
