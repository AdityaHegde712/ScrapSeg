"""Tests for simulator settings, the event queue and the belt workload."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.config import RuntimeConfig
from scrapseg.replay.workload import BeltRun, Workload
from scrapseg.sim.config import SimConfig
from scrapseg.sim.events import EventKind, EventQueue


def test_geometry_matches_design_example() -> None:
    c = SimConfig()
    assert c.travel_ns(2160) == 1_459_459_459
    assert c.nozzle_time_ns(0.0) == 1_719_334_719
    assert c.to_belt_y(1480.0, 1_000_000_000) == pytest.approx(0.0)


def test_from_runtime_uses_lead_and_interval() -> None:
    c = SimConfig.from_runtime(
        RuntimeConfig(actuation_lead_ms=25.0, frame_interval_ns=50_000_000, tile_overlap_px=160)
    )
    assert (c.actuation_lead_ns, c.frame_interval_ns) == (25_000_000, 50_000_000)


def test_equal_times_pop_in_kind_then_creation_order() -> None:
    q = EventQueue()
    for kind, name in [
        (EventKind.COMMIT, "c"),
        (EventKind.FRAME_ARRIVED, "f1"),
        (EventKind.JOB_FINISHED, "j"),
        (EventKind.FRAME_ARRIVED, "f2"),
    ]:
        q.push(5, kind, name)
    assert [q.pop().payload for _ in range(4)] == ["j", "f1", "f2", "c"]


def test_queue_refuses_events_in_the_past() -> None:
    q = EventQueue()
    q.push(5, EventKind.COMMIT)
    q.pop()
    with pytest.raises(ValueError, match="past"):
        q.push(4, EventKind.COMMIT)


def test_peek_shows_the_next_event_without_removing_it() -> None:
    q = EventQueue()
    assert q.peek() is None
    q.push(5, EventKind.COMMIT, "c")
    assert q.peek().payload == "c"
    assert len(q) == 1


def test_latest_frame_is_newest_captured() -> None:
    w = Workload([BeltRun("a", "r1", 3_000_000, 3)], SimConfig())
    assert w.latest_frame("a", 2_999_999) is None
    assert w.latest_frame("a", 13_000_000).frame_id == 1
    assert w.latest_frame("a", 12_999_999).frame_id == 0
    assert w.latest_frame("a", 10**12).frame_id == 2


def test_workload_rejects_duplicate_belts() -> None:
    with pytest.raises(ValueError, match="stream_id"):
        Workload([BeltRun("a", "r1", 0, 1), BeltRun("a", "r2", 0, 1)], SimConfig())


def test_run_ends_when_the_next_frame_would_have_arrived() -> None:
    w = Workload([BeltRun("a", "r1", 3_000_000, 3)], SimConfig())
    assert not w.has_ended("a", 32_999_999)
    assert w.has_ended("a", 33_000_000)
