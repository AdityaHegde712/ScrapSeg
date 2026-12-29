"""Tests for the belt tracker."""

from __future__ import annotations

from dataclasses import replace

import pytest

import sim_scenarios  # noqa: F401  (puts src on sys.path)
from scrapseg.contracts import Frame, InstanceObservation
from scrapseg.mock import MockBackend, MockPiece
from scrapseg.sim.config import SimConfig
from scrapseg.sim.tracker import BeltTracker

COPPER = MockPiece("cu1", "copper", 1000.0, 1300.0, 300.0, 0)
FRAME_NS = 10_000_000


@pytest.fixture
def tracker() -> BeltTracker:
    return BeltTracker(SimConfig())


def look(
    tracker: BeltTracker, piece: MockPiece, frame_id: int, stream_id: str = "a"
) -> tuple[int, ...]:
    frame = Frame(stream_id, frame_id, frame_id * FRAME_NS, "", 3840, 2160)
    seen = MockBackend({"r1": [piece]}, SimConfig()).predict("r1", frame, "frame_640", None)
    assert seen, "the piece should be in view"
    return tracker.update(stream_id, frame.capture_time_ns, seen)


def see(
    tracker: BeltTracker,
    frame_id: int,
    bbox: tuple[float, float, float, float] = (1000.0, 1180.0, 1300.0, 1480.0),
    scores: dict[str, float] | None = None,
) -> tuple[int, ...]:
    obs = InstanceObservation(
        "a", frame_id, 1, "copper", 1.0, bbox, class_scores=scores or {}
    )
    return tracker.update("a", frame_id * FRAME_NS, [obs])


def test_piece_first_seen_while_entering_becomes_one_full_track(tracker: BeltTracker) -> None:
    look(tracker, COPPER, frame_id=2)
    look(tracker, COPPER, frame_id=100)
    (track,) = tracker.active()
    assert track.bbox_xyxy_px == pytest.approx((1000.0, -300.0, 1300.0, 0.0))
    assert track.position == pytest.approx((1150.0, -150.0))
    assert (track.coordinate_frame, track.velocity) == ("belt_px", (0.0, 0.0))
    assert track.age_frames == 2


def test_leaving_piece_keeps_its_front_edge(tracker: BeltTracker) -> None:
    look(tracker, COPPER, frame_id=100)
    look(tracker, COPPER, frame_id=160)
    (track,) = tracker.active()
    assert track.bbox_xyxy_px == pytest.approx((1000.0, -300.0, 1300.0, 0.0))


def test_slanted_piece_cut_by_the_edge_stays_one_track(tracker: BeltTracker) -> None:
    # Early on only a narrow tip is visible, so IoU in the shared area is just 80/300 = 0.27.
    see(tracker, frame_id=20, bbox=(1000.0, 0.0, 1080.0, 296.0))
    see(tracker, frame_id=100, bbox=(1000.0, 880.0, 1300.0, 1480.0))
    (track,) = tracker.active()
    assert track.bbox_xyxy_px == pytest.approx((1000.0, -600.0, 1300.0, 0.0))


def test_split_piece_gives_two_tracks(tracker: BeltTracker) -> None:
    look(tracker, replace(COPPER, split=True), frame_id=100)
    assert len(tracker.active()) == 2


def test_equal_overlap_goes_to_the_higher_iou(tracker: BeltTracker) -> None:
    # A small box inside both a big and a medium one scores 1.0 against each.
    big = (1000.0, 880.0, 1600.0, 1480.0)
    medium = (1300.0, 1180.0, 1700.0, 1480.0)
    boxes = [InstanceObservation("a", 100, 1, "copper", 1.0, b) for b in (big, medium)]
    first, second = tracker.update("a", 100 * FRAME_NS, boxes)
    assert see(tracker, frame_id=100, bbox=(1310.0, 1190.0, 1590.0, 1470.0)) == (second,)
    assert first != second


def test_same_place_on_two_belts_stays_separate(tracker: BeltTracker) -> None:
    look(tracker, COPPER, frame_id=100, stream_id="a")
    look(tracker, COPPER, frame_id=100, stream_id="b")
    assert [t.stream_id for t in tracker.active()] == ["a", "b"]


def test_evidence_is_averaged(tracker: BeltTracker) -> None:
    see(tracker, frame_id=100, scores={"copper": 0.9, "steel": 0.1})
    see(tracker, frame_id=101, scores={"copper": 0.5, "steel": 0.5})
    (track,) = tracker.active()
    assert track.class_evidence == pytest.approx({"copper": 0.7, "steel": 0.3})
    assert track.uncertainty == pytest.approx(0.3)


def test_class_missing_from_a_look_counts_as_zero(tracker: BeltTracker) -> None:
    see(tracker, frame_id=100, scores={"copper": 0.8})
    see(tracker, frame_id=101, scores={"steel": 0.6})
    assert tracker.active()[0].class_evidence == pytest.approx({"copper": 0.4, "steel": 0.3})


def test_changing_a_returned_track_does_not_change_the_tracker(tracker: BeltTracker) -> None:
    (track_id,) = look(tracker, COPPER, frame_id=100)
    tracker.active()[0].class_evidence["copper"] = 0.0
    tracker.get(track_id).class_evidence["copper"] = 0.0
    assert tracker.active()[0].class_evidence["copper"] == 1.0


def test_committed_track_absorbs_later_looks(tracker: BeltTracker) -> None:
    (track_id,) = look(tracker, COPPER, frame_id=100)
    tracker.mark_committed(track_id)
    assert look(tracker, COPPER, frame_id=101) == (track_id,)
    assert tracker.active() == ()


def test_track_is_dropped_only_after_it_passes_the_nozzles(tracker: BeltTracker) -> None:
    (track_id,) = look(tracker, COPPER, frame_id=100)
    tracker.drop_passed(1_922_000_000)
    assert tracker.get(track_id).track_id == track_id
    tracker.drop_passed(1_923_000_000)
    with pytest.raises(KeyError):
        tracker.get(track_id)
