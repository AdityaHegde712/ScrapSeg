"""Which tiles a job covers.

The layout itself comes from `scrapseg.runtime.tiler`, so there is only one.
A tile is named after its corner because the tiler's `tile_id` repeats across rows.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
import re

import numpy as np

from scrapseg.contracts import VALID_JOB_KINDS
from scrapseg.runtime.tiler import TileSpec, extract_tile_row, extract_tiles, grid_origins
from scrapseg.sim.config import SimConfig

_TILE_NAME: re.Pattern[str] = re.compile(r"x(\d+)_y(\d+)")


def tile_name(x0: int, y0: int) -> str:
    return f"x{x0}_y{y0}"


def parse_tile_name(name: str) -> tuple[int, int]:
    match: re.Match[str] | None = _TILE_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"Not a tile name: {name!r}")
    return int(match[1]), int(match[2])


def resolve_tiles(
    job_kind: str, roi_xyxy_px: tuple[int, int, int, int] | None, config: SimConfig
) -> tuple[TileSpec, ...]:
    """Tiles that a job covers; empty for `frame_640`, which has none."""
    if job_kind not in VALID_JOB_KINDS:
        raise ValueError(f"Unknown job_kind: {job_kind!r}")
    if job_kind in ("frame_640", "tiles_all"):
        if roi_xyxy_px is not None:
            raise ValueError(f"{job_kind} covers the whole frame, so roi_xyxy_px must be None.")
        if job_kind == "frame_640":
            return ()
        crops = extract_tiles(_blank_frame(config), config.tile_size, config.tile_overlap_px)
        return _named((spec for spec, _ in crops), config)

    if roi_xyxy_px is None:
        raise ValueError(f"{job_kind} needs roi_xyxy_px.")
    x0, y0, x1, y1 = roi_xyxy_px
    width: int = config.frame_width if job_kind == "tile_row" else config.tile_size
    if (x1 - x0, y1 - y0) != (width, config.tile_size) or (job_kind == "tile_row" and x0 != 0):
        raise ValueError(f"roi_xyxy_px {roi_xyxy_px} is the wrong shape for {job_kind}.")
    if job_kind == "tile_row":
        crops = extract_tile_row(
            _blank_frame(config), config.tile_size, config.tile_overlap_px, y0
        )
        return _named((spec for spec, _ in crops), config)
    spec: TileSpec = TileSpec(
        tile_id=tile_name(x0, y0),
        x0=x0,
        y0=y0,
        tile_size=config.tile_size,
        valid_w=min(config.tile_size, config.frame_width - x0),
        valid_h=min(config.tile_size, config.frame_height - y0),
    )
    return _named([spec], config)


def _blank_frame(config: SimConfig) -> np.ndarray:
    # One shared zero byte: the tiler only needs the shape.
    return np.broadcast_to(np.uint8(0), (config.frame_height, config.frame_width, 3))


def _named(specs: Iterable[TileSpec], config: SimConfig) -> tuple[TileSpec, ...]:
    """Check that every corner is on the grid, and name each tile after its corner."""
    xs, ys = grid_origins(
        config.frame_width, config.frame_height, config.tile_size, config.tile_step_px
    )
    tiles: list[TileSpec] = []
    for spec in specs:
        if spec.x0 not in xs or spec.y0 not in ys:
            raise ValueError(
                f"Tile corner ({spec.x0}, {spec.y0}) is off the {config.tile_step_px} px grid."
            )
        tiles.append(replace(spec, tile_id=tile_name(spec.x0, spec.y0)))
    return tuple(tiles)
