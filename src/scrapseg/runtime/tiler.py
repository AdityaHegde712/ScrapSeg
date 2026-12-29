"""Zero-copy native-resolution tile extraction and coordinate unmapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TileSpec:
    tile_id: str
    x0: int
    y0: int
    tile_size: int
    valid_w: int
    valid_h: int

    @property
    def crop_key(self) -> tuple[int, int]:
        return (self.x0, self.y0)


def extract_tiles(
    image: np.ndarray,
    tile_size: int = 640,
    overlap_px: int = 64,
) -> list[tuple[TileSpec, np.ndarray]]:
    if tile_size <= 0:
        raise ValueError("tile_size must be positive.")
    if overlap_px < 0 or overlap_px >= tile_size:
        raise ValueError("overlap_px must satisfy 0 <= overlap_px < tile_size.")

    height, width = image.shape[:2]
    stride: int = tile_size - overlap_px

    ys: list[int] = list(range(0, max(1, height - tile_size + 1), stride))
    xs: list[int] = list(range(0, max(1, width - tile_size + 1), stride))
    if ys[-1] + tile_size < height:
        ys.append(max(0, height - tile_size))
    if xs[-1] + tile_size < width:
        xs.append(max(0, width - tile_size))

    results: list[tuple[TileSpec, np.ndarray]] = []
    for row, y0 in enumerate(ys):
        for col, x0 in enumerate(xs):
            crop: np.ndarray = image[y0 : y0 + tile_size, x0 : x0 + tile_size]
            valid_h, valid_w = crop.shape[:2]
            if valid_h != tile_size or valid_w != tile_size:
                padded: np.ndarray = np.zeros((tile_size, tile_size, 3), dtype=image.dtype)
                padded[:valid_h, :valid_w] = crop
                crop = padded

            spec: TileSpec = TileSpec(
                tile_id=f"r{row}_c{col}",
                x0=x0,
                y0=y0,
                tile_size=tile_size,
                valid_w=valid_w,
                valid_h=valid_h,
            )
            results.append((spec, crop))

    return results


def map_bbox_to_frame(
    bbox_xyxy_tile: tuple[float, float, float, float],
    spec: TileSpec,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox_xyxy_tile
    return (
        max(0.0, min(float(frame_width), x1 + spec.x0)),
        max(0.0, min(float(frame_height), y1 + spec.y0)),
        max(0.0, min(float(frame_width), x2 + spec.x0)),
        max(0.0, min(float(frame_height), y2 + spec.y0)),
    )


def map_polygon_to_frame(
    polygon_tile: tuple[tuple[float, float], ...],
    spec: TileSpec,
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[float, float], ...]:
    return tuple(
        (
            max(0.0, min(float(frame_width), px + spec.x0)),
            max(0.0, min(float(frame_height), py + spec.y0)),
        )
        for px, py in polygon_tile
    )


def _axis_origins(length: int, tile_size: int, step: int) -> list[int]:
    if length <= 0 or tile_size <= 0 or step <= 0:
        raise ValueError("Dimensions, tile size and step must be positive.")
    maximum = max(0, length - tile_size)
    origins = list(range(0, maximum + 1, step))
    # Preserve edge coverage when the frame boundary falls between grid steps.
    if origins[-1] != maximum:
        origins.append(maximum)
    return origins


def grid_origins(
    frame_w: int, frame_h: int, tile_size: int = 640, step_px: int = 160
) -> tuple[list[int], list[int]]:
    return (_axis_origins(frame_w, tile_size, step_px),
            _axis_origins(frame_h, tile_size, step_px))


def snap_roi_origin(
    cx: float, cy: float, frame_w: int, frame_h: int,
    tile_size: int = 640, step_px: int = 160,
) -> tuple[int, int]:
    xs, ys = grid_origins(frame_w, frame_h, tile_size, step_px)
    # Snap first, then clamp, allowing the exact bottom edge between grid steps.
    x = max(0, min(xs[-1], int((cx - tile_size / 2) / step_px + 0.5) * step_px))
    y = max(0, min(ys[-1], int((cy - tile_size / 2) / step_px + 0.5) * step_px))
    return x, y


def extract_tile_row(
    image: np.ndarray, tile_size: int = 640, overlap_px: int = 160,
    y0: int = 0,
) -> list[tuple[TileSpec, np.ndarray]]:
    height = image.shape[0]
    if y0 < 0 or y0 > max(0, height - tile_size):
        raise ValueError("y0 must keep the row within the frame.")
    row = image[y0:y0 + tile_size]
    return [(TileSpec(spec.tile_id, spec.x0, y0, spec.tile_size, spec.valid_w,
                      spec.valid_h), crop)
            for spec, crop in extract_tiles(row, tile_size, overlap_px)]


@dataclass(frozen=True)
class TileDetection:
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    tile: TileSpec


def _intersection(a: tuple[float, float, float, float],
                  b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def overlap_area_iou(a: TileDetection, b: TileDetection) -> float:
    def visible(tile: TileSpec) -> tuple[float, float, float, float]:
        return (tile.x0, tile.y0, tile.x0 + tile.valid_w, tile.y0 + tile.valid_h)

    shared = _intersection(visible(a.tile), visible(b.tile))
    clipped_a = _intersection(a.bbox, shared)
    clipped_b = _intersection(b.bbox, shared)
    intersection = _area(_intersection(clipped_a, clipped_b))
    union = _area(clipped_a) + _area(clipped_b) - intersection
    return intersection / union if union > 0 else 0.0


def overlap_smaller_area(a: TileDetection, b: TileDetection) -> float:
    """Compare boxes only inside the region visible to both source tiles."""
    visible_a = (a.tile.x0, a.tile.y0, a.tile.x0 + a.tile.valid_w,
                 a.tile.y0 + a.tile.valid_h)
    visible_b = (b.tile.x0, b.tile.y0, b.tile.x0 + b.tile.valid_w,
                 b.tile.y0 + b.tile.valid_h)
    shared = _intersection(visible_a, visible_b)
    clipped_a = _intersection(a.bbox, shared)
    clipped_b = _intersection(b.bbox, shared)
    smaller = min(_area(clipped_a), _area(clipped_b))
    return _area(_intersection(clipped_a, clipped_b)) / smaller if smaller else 0.0


def merge_tile_detections(
    detections: list[TileDetection], threshold: float = 0.8,
    class_agnostic: bool = False,
) -> list[TileDetection]:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1].")
    parents = list(range(len(detections)))

    def root(index: int) -> int:
        while parents[index] != index:
            index = parents[index]
        return index

    for i, a in enumerate(detections):
        for j in range(i + 1, len(detections)):
            b = detections[j]
            compatible_class = class_agnostic or a.class_id == b.class_id
            different_tiles = a.tile.crop_key != b.tile.crop_key
            if compatible_class and different_tiles and overlap_smaller_area(a, b) >= threshold:
                parents[root(j)] = root(i)

    groups: dict[int, list[TileDetection]] = {}
    for i, detection in enumerate(detections):
        groups.setdefault(root(i), []).append(detection)
    result = []
    for group in groups.values():
        best = max(group, key=lambda detection: detection.confidence)
        boxes = [detection.bbox for detection in group]
        bbox = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))
        result.append(TileDetection(bbox, best.confidence, best.class_id, best.tile))
    return result
