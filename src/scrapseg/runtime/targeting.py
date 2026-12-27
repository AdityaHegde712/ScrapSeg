"""Box-center vs. interior-mask targeting utilities for Track A evaluation.

Fixes both PR #7 review findings:
1. Adds 1 px border padding (+3 instead of +2) so cv2.distanceTransform treats
   all four raster edges as background and never pushes points onto the outline.
2. Breaks ties on long/thin shapes by choosing the point closest to the mask
   centroid among pixels with >= 95% of maximum clearance.
"""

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
    tie_clearance_ratio: float = 0.95,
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
    scale: float = min(1.0, float(max_raster_dim - 3) / max(width, height))

    # +3 ensures at least 1 px of zero background border on all four sides.
    raster_w: int = max(4, int(math.ceil(width * scale)) + 3)
    raster_h: int = max(4, int(math.ceil(height * scale)) + 3)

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
    max_dist: float = float(dist.max())

    ys, xs = np.nonzero(dist >= max_dist * tie_clearance_ratio)
    if len(xs) == 0:
        _, _, _, max_loc = cv2.minMaxLoc(dist)
        in_rx, in_ry = max_loc
    else:
        mask_ys, mask_xs = np.nonzero(mask > 0)
        cx_r: float = float(mask_xs.mean())
        cy_r: float = float(mask_ys.mean())
        d2: np.ndarray = (xs - cx_r) ** 2 + (ys - cy_r) ** 2
        best_idx: int = int(np.argmin(d2))
        in_rx = int(xs[best_idx])
        in_ry = int(ys[best_idx])

    in_x: float = min_x + float(in_rx - 1) / scale
    in_y: float = min_y + float(in_ry - 1) / scale
    offset: float = math.hypot(in_x - bc_x, in_y - bc_y)

    return TargetPointComparison(
        box_center_px=(bc_x, bc_y),
        mask_interior_px=(in_x, in_y),
        offset_px=offset,
        box_center_inside_mask=box_inside,
        clearance_radius_px=float(dist[in_ry, in_rx]) / scale,
    )
