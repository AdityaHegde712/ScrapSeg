#!/usr/bin/env python3
"""Prepare SteelDS a3 for YOLO26-seg training with strict hygiene guardrails.

Enforces PLAN.md Phase 2 rules:
- Paired, labeled a3 samples only (never a4).
- Discards unpaired images and orphan labels; logs all discards in manifest.
- Remaps classes 1 -> 0 (steel) and 2 -> 1 (copper).
- Clips all polygon coordinates strictly to [0.0, 1.0].
- Hardlinks images (falls back to copy) to avoid duplicating ~19 GB on disk.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

SRC_DIR: Path = Path(__file__).resolve().parent.parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.config import (
    CLASS_ID_TO_NAME,
    PROCESSED_DATA_ROOT,
    RAW_TO_YOLO_CLASS,
    STEELDS_ROOT,
)


IMAGE_SUFFIXES: set[str] = {".jpg", ".jpeg", ".png"}


@dataclass
class SplitStats:
    split: str
    paired_images: int = 0
    discarded_images_no_label: list[str] | None = None
    discarded_labels_no_image: list[str] | None = None
    clipped_rows: int = 0
    dropped_unknown_class_rows: int = 0
    instance_counts: dict[str, int] | None = None


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return

    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_label_file(src_label: Path, dst_label: Path) -> tuple[int, int, Counter[str]]:
    clipped_rows: int = 0
    dropped_rows: int = 0
    counts: Counter[str] = Counter()
    out_lines: list[str] = []

    for raw_line in src_label.read_text(encoding="utf-8").splitlines():
        stripped: str = raw_line.strip()
        if not stripped:
            continue

        parts: list[str] = stripped.split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            dropped_rows += 1
            continue

        raw_cls: int = int(parts[0])
        if raw_cls not in RAW_TO_YOLO_CLASS:
            dropped_rows += 1
            continue

        yolo_cls: int = RAW_TO_YOLO_CLASS[raw_cls]
        coords: np.ndarray = np.fromstring(stripped, dtype=np.float64, sep=" ")[1:]
        if float(coords.min()) < 0.0 or float(coords.max()) > 1.0:
            clipped_rows += 1
            coords = np.clip(coords, 0.0, 1.0)

        coord_str: str = " ".join(f"{val:.6f}" for val in coords)
        out_lines.append(f"{yolo_cls} {coord_str}")
        counts[CLASS_ID_TO_NAME[yolo_cls]] += 1

    dst_label.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return clipped_rows, dropped_rows, counts


def process_split(
    steelds_root: Path,
    out_root: Path,
    split: str,
    limit: int | None = None,
) -> SplitStats:
    src_images_dir: Path = steelds_root / "a3" / split / "images"
    src_labels_dir: Path = steelds_root / "a3" / split / "labels"
    dst_images_dir: Path = out_root / split / "images"
    dst_labels_dir: Path = out_root / split / "labels"

    if not src_images_dir.exists() or not src_labels_dir.exists():
        raise FileNotFoundError(f"Missing SteelDS a3/{split} images or labels directory.")

    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_labels_dir.mkdir(parents=True, exist_ok=True)

    image_map: dict[str, Path] = {
        p.stem: p for p in sorted(src_images_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES
    }
    label_map: dict[str, Path] = {
        p.stem: p for p in sorted(src_labels_dir.glob("*.txt"))
    }

    discarded_images: list[str] = sorted(
        image_map[stem].name for stem in (image_map.keys() - label_map.keys())
    )
    discarded_labels: list[str] = sorted(
        label_map[stem].name for stem in (label_map.keys() - image_map.keys())
    )
    paired_stems: list[str] = sorted(image_map.keys() & label_map.keys())
    if limit is not None:
        paired_stems = paired_stems[:limit]

    total_clipped: int = 0
    total_dropped: int = 0
    total_counts: Counter[str] = Counter()

    for idx, stem in enumerate(paired_stems, start=1):
        src_img: Path = image_map[stem]
        src_lbl: Path = label_map[stem]
        link_or_copy(src_img, dst_images_dir / src_img.name)
        clipped, dropped, counts = convert_label_file(src_lbl, dst_labels_dir / src_lbl.name)
        total_clipped += clipped
        total_dropped += dropped
        total_counts.update(counts)

        if idx % 1000 == 0 or idx == len(paired_stems):
            print(f"  [{split}] processed {idx}/{len(paired_stems)} paired samples", flush=True)

    return SplitStats(
        split=split,
        paired_images=len(paired_stems),
        discarded_images_no_label=discarded_images,
        discarded_labels_no_image=discarded_labels,
        clipped_rows=total_clipped,
        dropped_unknown_class_rows=total_dropped,
        instance_counts=dict(sorted(total_counts.items())),
    )


def write_dataset_yaml(out_root: Path) -> Path:
    yaml_path: Path = out_root / "steelds_a3.yaml"
    yaml_text: str = (
        f"path: {out_root.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: steel\n"
        "  1: copper\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def main() -> int:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Prepare SteelDS a3 paired, clipped dataset for YOLO26-seg."
    )
    parser.add_argument("--src", type=Path, default=STEELDS_ROOT)
    parser.add_argument("--out", type=Path, default=PROCESSED_DATA_ROOT)
    parser.add_argument("--limit", type=int, default=None)
    args: argparse.Namespace = parser.parse_args()

    stats: list[SplitStats] = []
    for split in ("train", "val", "test"):
        print(f"Preparing a3/{split}...", flush=True)
        stats.append(process_split(args.src, args.out, split, limit=args.limit))

    yaml_path: Path = write_dataset_yaml(args.out)
    manifest_path: Path = args.out / "manifest.json"
    manifest: dict[str, object] = {
        "dataset": "SteelDS-a3",
        "class_mapping_raw_to_yolo": RAW_TO_YOLO_CLASS,
        "yolo_names": CLASS_ID_TO_NAME,
        "yaml_path": yaml_path.as_posix(),
        "splits": [asdict(item) for item in stats],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {yaml_path} and {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
