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
