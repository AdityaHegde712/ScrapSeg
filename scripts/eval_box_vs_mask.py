#!/usr/bin/env python3
"""Evaluate box-center vs. interior-mask targeting across SteelDS a3/val."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.config import CLASS_ID_TO_NAME, PROCESSED_DATA_ROOT, REPO_ROOT
from scrapseg.runtime.targeting import compare_box_vs_mask


DEFAULT_LABELS_DIR: Path = PROCESSED_DATA_ROOT / "val" / "labels"
DEFAULT_OUT: Path = REPO_ROOT / "docs" / "box_vs_mask_eval.json"


def main() -> int:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Compare box-center vs. interior-mask targeting on SteelDS a3/val."
    )
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    parser.add_argument("--width", type=int, default=3840)
    parser.add_argument("--height", type=int, default=2160)
    parser.add_argument("--sample-frames", type=int, default=300)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args: argparse.Namespace = parser.parse_args()

    label_files: list[Path] = sorted(args.labels_dir.glob("*.txt"))
    if not label_files:
        raise FileNotFoundError(f"No label files found in {args.labels_dir}")

    step: int = max(1, len(label_files) // args.sample_frames)
    selected: list[Path] = label_files[::step][: args.sample_frames]

    stats: dict[str, dict[str, object]] = {}
    for cls_name in ("steel", "copper"):
        stats[cls_name] = {"offsets": [], "box_outside": 0, "total": 0}

    for lbl_path in selected:
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            stripped: str = line.strip()
            if not stripped:
                continue

            parts: list[str] = stripped.split()
            cls_id: int = int(parts[0])
            cls_name = CLASS_ID_TO_NAME.get(cls_id)
            if cls_name is None:
                continue

            coords: np.ndarray = np.fromstring(stripped, dtype=np.float32, sep=" ")[1:]
            pts: np.ndarray = coords.reshape(-1, 2)
            poly_px: tuple[tuple[float, float], ...] = tuple(
                (float(x * args.width), float(y * args.height)) for x, y in pts
            )
            if len(poly_px) < 3:
                continue

            comp = compare_box_vs_mask(poly_px)
            bucket = stats[cls_name]
            bucket["total"] = int(bucket["total"]) + 1
            if not comp.box_center_inside_mask:
                bucket["box_outside"] = int(bucket["box_outside"]) + 1
            bucket["offsets"].append(comp.offset_px)

    report: dict[str, object] = {
        "frame_wh": [args.width, args.height],
        "sampled_frames": len(selected),
        "classes": {},
    }
    for cls_name, bucket in stats.items():
        total: int = int(bucket["total"])
        box_outside: int = int(bucket["box_outside"])
        offsets_arr: np.ndarray = np.array(bucket["offsets"], dtype=np.float64)
        report["classes"][cls_name] = {
            "instances": total,
            "box_center_outside_mask": box_outside,
            "box_center_miss_rate_pct": round(100.0 * box_outside / total, 2) if total else 0.0,
            "offset_p50_px": round(float(np.percentile(offsets_arr, 50)), 2) if total else 0.0,
            "offset_p95_px": round(float(np.percentile(offsets_arr, 95)), 2) if total else 0.0,
            "offset_max_px": round(float(offsets_arr.max()), 2) if total else 0.0,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
