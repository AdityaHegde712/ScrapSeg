"""Box-center vs. interior-mask targeting utilities for Track A evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class TargetPointComparison:
    box_center_px: tuple[float, float]
    mask_interior_px: tuple[float, float]
    offset_px: float
    box_center_inside_mask: bool
    clearance_radius_px: float


def box_center(bbox_xyxy_px: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox_xyxy_px
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def compare_box_vs_mask(
    polygon_px: tuple[tuple[float, float], ...],
    max_raster_dim: int = 256,
) -> TargetPointComparison:
    if len(polygon_px) < 3:
        raise ValueError("polygon_px must contain at least 3 vertices.")

    pts: np.ndarray = np.array(polygon_px, dtype=np.float32)
    min_x: float = float(pts[:, 0].min())
    min_y: float = float(pts[:, 1].min())
    max_x: float = float(pts[:, 0].max())
    max_y: float = float(pts[:, 1].max())

    width: float = max(1.0, max_x - min_x)
    height: float = max(1.0, max_y - min_y)
    scale: float = min(1.0, float(max_raster_dim - 2) / max(width, height))

    raster_w: int = max(3, int(math.ceil(width * scale)) + 2)
    raster_h: int = max(3, int(math.ceil(height * scale)) + 2)

    local_pts: np.ndarray = np.empty_like(pts, dtype=np.int32)
    local_pts[:, 0] = np.round((pts[:, 0] - min_x) * scale).astype(np.int32) + 1
    local_pts[:, 1] = np.round((pts[:, 1] - min_y) * scale).astype(np.int32) + 1

    mask: np.ndarray = np.zeros((raster_h, raster_w), dtype=np.uint8)
    cv2.fillPoly(mask, [local_pts], 1)

    bc_x, bc_y = box_center((min_x, min_y, max_x, max_y))
    bc_rx: int = int(np.clip(round((bc_x - min_x) * scale) + 1, 0, raster_w - 1))
    bc_ry: int = int(np.clip(round((bc_y - min_y) * scale) + 1, 0, raster_h - 1))
    box_inside: bool = bool(mask[bc_ry, bc_rx] > 0)

    dist: np.ndarray = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, max_dist, _, max_loc = cv2.minMaxLoc(dist)
    in_rx, in_ry = max_loc
    in_x: float = min_x + float(in_rx - 1) / scale
    in_y: float = min_y + float(in_ry - 1) / scale
    offset: float = math.hypot(in_x - bc_x, in_y - bc_y)

    return TargetPointComparison(
        box_center_px=(bc_x, bc_y),
        mask_interior_px=(in_x, in_y),
        offset_px=offset,
        box_center_inside_mask=box_inside,
        clearance_radius_px=float(max_dist) / scale,
    )
