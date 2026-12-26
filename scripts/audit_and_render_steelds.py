#!/usr/bin/env python3
"""Audit SteelDS splits and render an OpenCV segmentation overlay video.

Follows clean-code standards: relative pathlib.Path resolution, explicit type
annotations, and minimal dependencies (stdlib + OpenCV + NumPy).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

import cv2
import numpy as np


REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR: Path = REPO_ROOT / "data" / "steelds"
DEFAULT_OUTPUT_VIDEO: Path = REPO_ROOT / "scratch" / "a3_train_overlay.mp4"

CLASS_NAMES: dict[int, str] = {
    0: "bg",
    1: "steel",
    2: "copper",
}

# BGR colors for OpenCV rendering.
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (140, 140, 140),
    1: (255, 160, 40),
    2: (0, 120, 255),
}

FRAME_NAME_PATTERN: re.Pattern[str] = re.compile(r"^(.*?)_(\d+)$")


@dataclass(frozen=True)
class PolygonInstance:
    row_idx: int
    class_id: int
    points_norm: np.ndarray  # shape (N, 2) float32 in [0, 1]


def parse_label_file(label_path: Path) -> list[PolygonInstance]:
    if not label_path.exists():
        return []

    instances: list[PolygonInstance] = []
    raw_lines: list[str] = label_path.read_text(encoding="utf-8").splitlines()
    for row_idx, line in enumerate(raw_lines):
        stripped: str = line.strip()
        if not stripped:
            continue

        parts: list[str] = stripped.split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            raise ValueError(f"Malformed polygon row {row_idx} in {label_path}")

        class_id: int = int(parts[0])
        coords: np.ndarray = np.fromstring(stripped, dtype=np.float32, sep=" ")[1:]
        points: np.ndarray = coords.reshape(-1, 2)
        instances.append(PolygonInstance(row_idx=row_idx, class_id=class_id, points_norm=points))

    return instances


def group_sequences(image_paths: list[Path]) -> dict[str, list[tuple[int, Path]]]:
    sequences: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for img_path in image_paths:
        match: re.Match[str] | None = FRAME_NAME_PATTERN.match(img_path.stem)
        if match is None:
            sequences["unknown"].append((-1, img_path))
            continue

        seq_name: str = match.group(1)
        frame_num: int = int(match.group(2))
        sequences[seq_name].append((frame_num, img_path))

    for seq_name in sequences:
        sequences[seq_name].sort(key=lambda item: (item[0], item[1].name))

    return dict(sorted(sequences.items()))


def collect_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []

    image_paths: list[Path] = [
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return sorted(image_paths)


def audit_subset(data_dir: Path, subset: str, split: str) -> None:
    split_dir: Path = data_dir / subset / split
    images_dir: Path = split_dir / "images"
    labels_dir: Path = split_dir / "labels"
    videos_dir: Path = split_dir / "videos"

    image_paths: list[Path] = collect_images(images_dir)
    video_count: int = len(list(videos_dir.glob("*.mp4"))) if videos_dir.exists() else 0
    has_labels: bool = labels_dir.exists()

    print(f"\n=== {subset}/{split} ===")
    print(f"  images: {len(image_paths)} | videos: {video_count} | labels_dir: {has_labels}")
    if not image_paths:
        return

    sequences: dict[str, list[tuple[int, Path]]] = group_sequences(image_paths)
    print(f"  sequences ({len(sequences)}):")
    for seq_name, items in sequences.items():
        frame_nums: list[int] = [num for num, _ in items if num >= 0]
        gap_count: int = 0
        if frame_nums:
            expected_span: int = frame_nums[-1] - frame_nums[0] + 1
            gap_count = expected_span - len(set(frame_nums))
            print(
                f"    - {seq_name}: {len(items)} frames "
                f"(idx {frame_nums[0]}..{frame_nums[-1]}, gaps={gap_count})"
            )
        else:
            print(f"    - {seq_name}: {len(items)} frames")

    if not has_labels:
        return

    label_files: list[Path] = sorted(labels_dir.glob("*.txt"))
    image_stems: set[str] = {p.stem for p in image_paths}
    label_stems: set[str] = {p.stem for p in label_files}
    missing_labels: int = len(image_stems - label_stems)
    orphan_labels: int = len(label_stems - image_stems)

    class_counts: Counter[int] = Counter()
    min_coord: float = float("inf")
    max_coord: float = float("-inf")
    out_of_bounds_rows: int = 0
    empty_label_files: int = 0
    sample_errors: int = 0

    for label_path in label_files:
        try:
            instances: list[PolygonInstance] = parse_label_file(label_path)
        except ValueError:
            sample_errors += 1
            continue

        if not instances:
            empty_label_files += 1
            continue

        for inst in instances:
            class_counts[inst.class_id] += 1
            row_min: float = float(inst.points_norm.min())
            row_max: float = float(inst.points_norm.max())
            min_coord = min(min_coord, row_min)
            max_coord = max(max_coord, row_max)
            if row_min < 0.0 or row_max > 1.0:
                out_of_bounds_rows += 1

    print(
        f"  labels: {len(label_files)} | missing_for_img: {missing_labels} | "
        f"orphan: {orphan_labels} | empty: {empty_label_files} | malformed: {sample_errors}"
    )
    print(f"  coord range: [{min_coord:.6f}, {max_coord:.6f}] | out_of_bounds_rows: {out_of_bounds_rows}")
    class_summary: str = ", ".join(
        f"{cid} ({CLASS_NAMES.get(cid, 'unknown')}): {cnt}"
        for cid, cnt in sorted(class_counts.items())
    )
    print(f"  instance counts by class: {class_summary}")


def render_overlay_video(
    data_dir: Path,
    subset: str,
    split: str,
    sequence_filter: str | None,
    start_idx: int,
    frame_count: int,
    fps: float,
    scale: float,
    output_path: Path,
) -> Path:
    split_dir: Path = data_dir / subset / split
    images_dir: Path = split_dir / "images"
    labels_dir: Path = split_dir / "labels"

    image_paths: list[Path] = collect_images(images_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    sequences: dict[str, list[tuple[int, Path]]] = group_sequences(image_paths)
    selected_seq: str = sequence_filter if sequence_filter else next(iter(sequences))
    if selected_seq not in sequences:
        available: str = ", ".join(sequences.keys())
        raise ValueError(f"Sequence '{selected_seq}' not found. Available: {available}")

    frames: list[tuple[int, Path]] = sequences[selected_seq][start_idx : start_idx + frame_count]
    if not frames:
        raise ValueError(f"No frames selected for sequence '{selected_seq}' at start={start_idx}")

    first_frame: np.ndarray | None = cv2.imread(str(frames[0][1]))
    if first_frame is None:
        raise RuntimeError(f"Failed to read first frame: {frames[0][1]}")

    out_w: int = int(first_frame.shape[1] * scale)
    out_h: int = int(first_frame.shape[0] * scale)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc: int = cv2.VideoWriter_fourcc(*"mp4v")
    writer: cv2.VideoWriter = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    try:
        for offset, (frame_num, img_path) in enumerate(frames):
            image: np.ndarray | None = cv2.imread(str(img_path))
            if image is None:
                print(f"  Warning: skipped unreadable frame {img_path.name}")
                continue

            if scale != 1.0:
                image = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)

            label_path: Path = labels_dir / f"{img_path.stem}.txt"
            instances: list[PolygonInstance] = parse_label_file(label_path)

            overlay: np.ndarray = image.copy()
            per_class: Counter[int] = Counter()
            for inst in instances:
                per_class[inst.class_id] += 1
                color: tuple[int, int, int] = CLASS_COLORS.get(inst.class_id, (255, 255, 255))
                pts_px: np.ndarray = np.empty_like(inst.points_norm, dtype=np.int32)
                pts_px[:, 0] = np.clip(np.round(inst.points_norm[:, 0] * out_w), 0, out_w - 1)
                pts_px[:, 1] = np.clip(np.round(inst.points_norm[:, 1] * out_h), 0, out_h - 1)
                cv2.fillPoly(overlay, [pts_px], color)
                cv2.polylines(image, [pts_px], isClosed=True, color=color, thickness=2)

            blended: np.ndarray = cv2.addWeighted(overlay, 0.28, image, 0.72, 0.0)

            for inst in instances:
                color = CLASS_COLORS.get(inst.class_id, (255, 255, 255))
                cx: int = int(np.clip(round(float(inst.points_norm[:, 0].mean()) * out_w), 0, out_w - 1))
                cy: int = int(np.clip(round(float(inst.points_norm[:, 1].mean()) * out_h), 0, out_h - 1))
                cls_name: str = CLASS_NAMES.get(inst.class_id, str(inst.class_id))
                tag: str = f"r{inst.row_idx}:{cls_name}"
                cv2.circle(blended, (cx, cy), 4, color, -1)
                cv2.putText(
                    blended,
                    tag,
                    (cx + 6, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    blended,
                    tag,
                    (cx + 6, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            counts_str: str = (
                f"bg={per_class[0]} steel={per_class[1]} copper={per_class[2]}"
            )
            banner: str = (
                f"{img_path.name} | seq={selected_seq} frame={frame_num} "
                f"({offset + 1}/{len(frames)}) | {counts_str}"
            )
            cv2.rectangle(blended, (0, 0), (out_w, 36), (20, 20, 20), -1)
            cv2.putText(
                blended,
                banner,
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(blended)
    finally:
        writer.release()

    print(
        f"\nRendered {len(frames)} frames from {subset}/{split}/{selected_seq} "
        f"({out_w}x{out_h} @ {fps} fps) -> {output_path}"
    )
    return output_path


def main() -> int:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Audit SteelDS subsets and render a segmentation overlay clip."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--subset", type=str, default="a3")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--sequence", type=str, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--scale", type=float, default=0.35)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_VIDEO)
    args: argparse.Namespace = parser.parse_args()

    if not args.skip_audit:
        for subset in ("a3", "a4"):
            if not (args.data_dir / subset).exists():
                continue
            for split in ("train", "val", "test"):
                audit_subset(args.data_dir, subset, split)

    if args.audit_only:
        return 0

    render_overlay_video(
        data_dir=args.data_dir,
        subset=args.subset,
        split=args.split,
        sequence_filter=args.sequence,
        start_idx=args.start,
        frame_count=args.count,
        fps=args.fps,
        scale=args.scale,
        output_path=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
