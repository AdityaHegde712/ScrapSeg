"""Tests for tile lookup and job times."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.replay.latency import FixedLatency
from scrapseg.replay.tiles import parse_tile_name, resolve_tiles
from scrapseg.runtime.tiler import grid_origins
from scrapseg.sim.config import SimConfig

Roi = tuple[int, int, int, int]


def corners(kind: str, roi: Roi | None = None) -> list[tuple[int, int]]:
    return [(t.x0, t.y0) for t in resolve_tiles(kind, roi, SimConfig())]


def test_resolve_tiles_per_job_kind() -> None:
    assert corners("frame_640") == []
    assert len(corners("tiles_all")) == 40
    assert corners("tile_1", (480, 1520, 1120, 2160)) == [(480, 1520)]
    assert corners("tile_row", (0, 1120, 3840, 1760)) == [
        (x, 1120) for x in (0, 480, 960, 1440, 1920, 2400, 2880, 3200)
    ]


def test_every_tile_corner_is_on_the_grid() -> None:
    xs, ys = grid_origins(3840, 2160)
    assert len(xs) * len(ys) == 231
    assert all(x in xs and y in ys for x, y in corners("tiles_all"))


def test_tile_names_are_unique_and_reversible() -> None:
    rows = [resolve_tiles("tile_row", (0, y, 3840, y + 640), SimConfig()) for y in (0, 960)]
    names = [t.tile_id for row in rows for t in row]
    assert len(set(names)) == 16
    assert parse_tile_name("x480_y960") == (480, 960)
    with pytest.raises(ValueError):
        parse_tile_name("r0_c0")


def test_old_overlap_is_an_error() -> None:
    with pytest.raises(ValueError, match="grid"):
        resolve_tiles("tiles_all", None, SimConfig(tile_overlap_px=64))


@pytest.mark.parametrize(
    ("kind", "roi"),
    [
        ("tiles_al", None),
        ("tile_1", None),
        ("tile_1", (10, 0, 650, 640)),
        ("tile_row", (0, 100, 3840, 740)),
        ("frame_640", (0, 0, 640, 640)),
    ],
)
def test_resolve_tiles_rejects_bad_jobs(kind: str, roi: Roi | None) -> None:
    with pytest.raises(ValueError):
        resolve_tiles(kind, roi, SimConfig())


def test_fixed_latency_rejects_zero_and_unknown() -> None:
    with pytest.raises(ValueError):
        FixedLatency({"tile_1": 0})
    with pytest.raises(KeyError):
        FixedLatency({"tile_1": 5}).duration_ns("tile_row", 0)
