"""Tests for tile lookup and job times."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sim_scenarios import request, run_script
from scrapseg.contracts import VALID_JOB_KINDS
from scrapseg.replay.latency import FixedLatency, OrderedTraceLatency, TraceLatency
from scrapseg.replay.tiles import parse_tile_name, resolve_tiles
from scrapseg.runtime.tiler import grid_origins
from scrapseg.sim.config import SimConfig

Roi = tuple[int, int, int, int]
TRACE: list[int] = [10_000_000 + i for i in range(1000)]
W = 50_000_000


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
    with pytest.raises(ValueError, match="tile_observation"):  # says how to fix it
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


def test_same_start_gives_same_duration() -> None:
    a = TraceLatency({"tile_1": TRACE}, seed=1)
    b = TraceLatency({"tile_1": TRACE}, seed=1)
    b.duration_ns("tile_1", 999)  # earlier calls must not matter
    assert a.duration_ns("tile_1", 5_000_000_000) == b.duration_ns("tile_1", 5_000_000_000)


def test_windows_follow_the_recording_order() -> None:
    model = TraceLatency({"tile_1": TRACE}, seed=1)
    picks = [TRACE.index(model.duration_ns("tile_1", i * W)) for i in range(5)]
    assert picks == [(picks[0] + i) % 1000 for i in range(5)]
    assert model.duration_ns("tile_1", W - 1) == model.duration_ns("tile_1", 0)


def test_common_time_mode_repeats_within_a_window_and_skips_over_jumps() -> None:
    model = TraceLatency({"tile_1": TRACE}, seed=1)
    first = TRACE.index(model.duration_ns("tile_1", 0))
    starts = [0, 10_000_000, 20_000_000, W, 5 * W]
    picks = [TRACE.index(model.duration_ns("tile_1", start)) for start in starts]
    assert [(pick - first) % 1000 for pick in picks] == [0, 0, 0, 1, 5]


def test_ordered_mode_uses_every_sample_once_in_recording_order() -> None:
    model = OrderedTraceLatency({"tile_1": TRACE}, seed=1)
    # Starts that repeat, sit close together and jump: none of it may matter.
    starts = [0, 0, 10_000_000, 20_000_000, W, 100 * W]
    picks = [TRACE.index(model.duration_ns("tile_1", starts[i % 6])) for i in range(1001)]
    assert picks == [(picks[0] + i) % 1000 for i in range(1001)]


def test_ordered_mode_keeps_a_separate_place_for_each_kind() -> None:
    model = OrderedTraceLatency({"tile_1": TRACE, "tile_row": [3 * t for t in TRACE]}, seed=1)
    kinds = ["tile_1", "tile_1", "tile_row", "tile_1", "tile_row"]
    durations = [model.duration_ns(kind, 0) for kind in kinds]
    first = TRACE.index(durations[0])
    expected = [(1, 0), (1, 1), (3, 0), (1, 2), (3, 1)]
    assert durations == [scale * TRACE[(first + i) % 1000] for scale, i in expected]


def test_ordered_mode_starts_where_the_seed_says() -> None:
    first = [OrderedTraceLatency({"tile_1": TRACE}, seed=s).duration_ns("tile_1", 0) for s in (1, 1, 2)]
    assert first[0] == first[1] != first[2]


def test_a_run_uses_one_ordered_sample_per_job() -> None:
    trace = [5_000_000, 9_000_000, 7_000_000, 6_000_000]
    result = run_script(
        [(i * 100_000_000, request(f"r{i}", "tile_1")) for i in range(4)],
        latency=OrderedTraceLatency({"tile_1": trace}, seed=1),
    )
    used = [e.actual_cost_ns for e in result.evidence]
    first = trace.index(used[0])
    assert used == trace[first:] + trace[:first]


def test_all_kinds_share_one_position() -> None:
    model = TraceLatency({"tile_1": TRACE, "tile_row": [3 * t for t in TRACE]}, seed=1)
    assert all(
        model.duration_ns("tile_row", i * W) == 3 * model.duration_ns("tile_1", i * W)
        for i in range(20)
    )


def test_seed_changes_the_durations() -> None:
    one, two = (TraceLatency({"tile_1": TRACE}, seed=s) for s in (1, 2))
    assert one.duration_ns("tile_1", 0) != two.duration_ns("tile_1", 0)


@pytest.mark.parametrize(
    "bad", [{}, {"tile_1": []}, {"tile_1": [0]}, {"tile_1": [1, 2], "tile_row": [1]}]
)
@pytest.mark.parametrize("mode", [TraceLatency, OrderedTraceLatency])
def test_bad_samples_are_rejected(
    mode: type[TraceLatency] | type[OrderedTraceLatency], bad: dict[str, list[int]]
) -> None:
    with pytest.raises(ValueError):
        mode(bad, seed=1)


def test_window_must_be_positive() -> None:
    with pytest.raises(ValueError, match="window_ns"):
        TraceLatency({"tile_1": TRACE}, seed=1, window_ns=0)


@pytest.mark.parametrize("mode", [TraceLatency, OrderedTraceLatency])
def test_real_recording_loads(mode: type[TraceLatency] | type[OrderedTraceLatency]) -> None:
    model = mode.from_profile(
        SRC_DIR.parent / "docs" / "headroom_raw_samples.json", seed=1
    )
    # Plausible for these jobs on the RTX 5060, which also catches a wrong unit.
    assert all(1_000_000 < model.duration_ns(kind, 0) < 1_000_000_000 for kind in VALID_JOB_KINDS)
    with pytest.raises(KeyError):
        model.duration_ns("cpu_jpeg_decode", 0)
