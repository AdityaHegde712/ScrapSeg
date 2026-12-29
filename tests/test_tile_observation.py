"""Tests that real tiler output reaches the tracker under coordinate-based tile names."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.contracts import Frame, InstanceObservation
from scrapseg.replay.tiles import resolve_tiles, tile_observation
from scrapseg.runtime.tiler import (
    TileDetection,
    TileSpec,
    extract_tile_row,
    extract_tiles,
    map_bbox_to_frame,
)
from scrapseg.sim.config import SimConfig
from scrapseg.sim.tracker import BeltTracker

FRAME = Frame("a", 100, 1_000_000_000, "", 3840, 2160)
IMAGE = np.broadcast_to(np.uint8(0), (2160, 3840, 3))
FULL_LAYOUT: list[TileSpec] = [spec for spec, _ in extract_tiles(IMAGE, overlap_px=160)]
Box = tuple[float, float, float, float]


def row(y0: int) -> list[TileSpec]:
    return [spec for spec, _ in extract_tile_row(IMAGE, y0=y0)]


def look(specs: list[TileSpec], piece: Box) -> list[InstanceObservation]:
    """What a perfect model would report for each tile that sees the piece."""
    seen: list[InstanceObservation] = []
    for spec in specs:
        box = (
            max(piece[0], spec.x0),
            max(piece[1], spec.y0),
            min(piece[2], spec.x0 + spec.valid_w),
            min(piece[3], spec.y0 + spec.valid_h),
        )
        if box[0] < box[2] and box[1] < box[3]:
            seen.append(tile_observation(TileDetection(box, 0.9, 1, spec), FRAME))
    return seen


def test_observation_keeps_the_detection_and_names_the_tile_by_its_corner() -> None:
    spec = row(960)[1]
    assert spec.tile_id == "r0_c1"
    box = (500.0, 1000.0, 600.0, 1100.0)
    assert tile_observation(TileDetection(box, 0.9, 1, spec), FRAME) == InstanceObservation(
        stream_id="a",
        frame_id=100,
        class_id=1,
        class_name="copper",
        confidence=0.9,
        bbox_xyxy_px=box,
        source_tile="x480_y960",
    )


def test_rows_that_share_tile_ids_get_different_names() -> None:
    top, middle = row(0)[1], row(960)[1]
    assert top.tile_id == middle.tile_id
    names = [
        tile_observation(TileDetection((0.0, 0.0, 1.0, 1.0), 0.9, 0, spec), FRAME).source_tile
        for spec in (top, middle)
    ]
    assert names == ["x480_y0", "x480_y960"]


@pytest.mark.parametrize("specs", [row(960), FULL_LAYOUT], ids=["row", "full layout"])
def test_tracker_accepts_real_tiler_output(specs: list[TileSpec]) -> None:
    # Whole in the tiles at y 960 and 1440; the full layout also sees part of it at y 1520.
    piece: Box = (1000.0, 1450.0, 1100.0, 1550.0)
    tracker = BeltTracker(SimConfig())
    observations = look(specs, piece)
    assert len(observations) >= 2  # neighbouring tiles overlap
    assert len(set(tracker.update("a", FRAME.capture_time_ns, observations))) == 1


def test_a_row_and_the_full_layout_find_the_same_track() -> None:
    piece: Box = (1000.0, 1450.0, 1100.0, 1550.0)
    tracker = BeltTracker(SimConfig())
    first = tracker.update("a", FRAME.capture_time_ns, look(row(960), piece))
    second = tracker.update("a", FRAME.capture_time_ns, look(FULL_LAYOUT, piece))
    assert set(first) == set(second) == {1}


def test_cached_crop_reaches_the_tracker_by_its_corner() -> None:
    # One entry of a frame's "crops" in the files written by scripts/cache_tile_predictions.py.
    key = "480,1520"
    crop = {
        "x0": 480,
        "y0": 1520,
        "detections": [
            {"class_id": 0, "confidence": 0.7, "bbox_xyxy": [20.0, 30.0, 120.0, 90.0]}
        ],
    }
    x0, y0 = crop["x0"], crop["y0"]
    (spec,) = resolve_tiles("tile_1", (x0, y0, x0 + 640, y0 + 640), SimConfig())
    (saved,) = crop["detections"]
    box = map_bbox_to_frame(tuple(saved["bbox_xyxy"]), spec, FRAME.width, FRAME.height)
    obs = tile_observation(
        TileDetection(box, saved["confidence"], saved["class_id"], spec), FRAME
    )
    assert (obs.class_name, obs.bbox_xyxy_px) == ("steel", (500.0, 1550.0, 600.0, 1610.0))
    assert obs.source_tile == "x{}_y{}".format(*key.split(","))
    assert BeltTracker(SimConfig()).update("a", FRAME.capture_time_ns, [obs]) == (1,)


def test_unknown_class_is_an_error() -> None:
    with pytest.raises(ValueError, match="class_id"):
        tile_observation(TileDetection((0.0, 0.0, 1.0, 1.0), 0.9, 9, FULL_LAYOUT[0]), FRAME)
