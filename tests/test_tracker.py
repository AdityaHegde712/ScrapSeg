"""Tests for the belt tracker."""

from __future__ import annotations

from dataclasses import replace

import pytest

from sim_scenarios import COPPER
from scrapseg.contracts import Frame, InstanceObservation
from scrapseg.mock import MockBackend, MockPiece
from scrapseg.sim.config import SimConfig
from scrapseg.sim.tracker import BeltTracker

FRAME_NS = 10_000_000


@pytest.fixture
def tracker() -> BeltTracker:
    return BeltTracker(SimConfig())


def look(
    tracker: BeltTracker,
    piece: MockPiece,
    frame_id: int,
    stream_id: str = "a",
    kind: str = "frame_640",
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[int, ...]:
    frame = Frame(stream_id, frame_id, frame_id * FRAME_NS, "", 3840, 2160)
    seen = MockBackend({"r1": [piece]}, SimConfig()).predict("r1", frame, kind, roi)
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


# --- Partial looks must not shrink a good track ---


def test_slanted_piece_leaving_keeps_its_full_width(tracker: BeltTracker) -> None:
    # A 45 degree bar, 400 px each way. At frame 160 its front is at 2368, so only
    # the tail is still in the image: 1968 to 2160, and 192 px wide.
    see(tracker, frame_id=100, bbox=(1000.0, 1080.0, 1400.0, 1480.0))
    see(tracker, frame_id=160, bbox=(1000.0, 1968.0, 1192.0, 2160.0))
    (track,) = tracker.active()
    assert track.bbox_xyxy_px == pytest.approx((1000.0, -400.0, 1400.0, 0.0))


def test_box_that_stops_short_of_the_edge_keeps_the_front(tracker: BeltTracker) -> None:
    # At frame 155 the front is at 2294, past the image. The box ends 3 px above the edge.
    see(tracker, frame_id=100, bbox=(1000.0, 1180.0, 1300.0, 1480.0))
    see(tracker, frame_id=155, bbox=(1000.0, 1994.0, 1300.0, 2157.0))
    (track,) = tracker.active()
    assert track.bbox_xyxy_px == pytest.approx((1000.0, -300.0, 1300.0, 0.0))


def test_look_through_one_tile_keeps_the_full_box(tracker: BeltTracker) -> None:
    # The tile at x 480 ends at 1120, so it sees only part of the piece.
    look(tracker, COPPER, frame_id=100)
    look(tracker, COPPER, frame_id=101, kind="tile_1", roi=(480, 960, 1120, 1600))
    (track,) = tracker.active()
    assert track.bbox_xyxy_px == pytest.approx((1000.0, -300.0, 1300.0, 0.0))


def test_whole_look_replaces_the_old_box(tracker: BeltTracker) -> None:
    see(tracker, frame_id=100, bbox=(1000.0, 1180.0, 1300.0, 1480.0))
    see(tracker, frame_id=101, bbox=(1010.0, 1204.8, 1290.0, 1484.8))
    (track,) = tracker.active()
    assert track.bbox_xyxy_px == pytest.approx((1010.0, -290.0, 1290.0, -10.0))


# --- Matching ---


@pytest.mark.parametrize("copper_first", [True, False])
def test_piece_inside_another_box_keeps_its_own_track(
    tracker: BeltTracker, copper_first: bool
) -> None:
    pieces = [
        MockPiece("st1", "steel", 1000.0, 1600.0, 600.0, 0),
        MockPiece("cu1", "copper", 1200.0, 1350.0, 150.0, 151_351_351),
    ]
    if copper_first:
        pieces.reverse()
    backend = MockBackend({"r1": pieces}, SimConfig())
    for frame_id in range(60, 160, 2):
        frame = Frame("a", frame_id, frame_id * FRAME_NS, "", 3840, 2160)
        tracker.update("a", frame.capture_time_ns, backend.predict("r1", frame, "frame_640", None))
    assert sorted(tuple(t.class_evidence.items()) for t in tracker.active()) == [
        (("copper", 1.0),),
        (("steel", 1.0),),
    ]


def test_piece_seen_in_two_tiles_is_one_track_with_one_age(tracker: BeltTracker) -> None:
    ids = look(tracker, COPPER, frame_id=100, kind="tile_row", roi=(0, 960, 3840, 1600))
    assert len(ids) == 1
    (track,) = tracker.active()
    assert track.bbox_xyxy_px == pytest.approx((1000.0, -300.0, 1300.0, 0.0))
    assert track.age_frames == 1


def test_two_boxes_in_one_view_never_share_a_track(tracker: BeltTracker) -> None:
    (whole,) = look(tracker, COPPER, frame_id=100)
    halves = look(tracker, replace(COPPER, split=True), frame_id=101)
    assert len(halves) == 2
    assert whole in halves


def test_half_overlapping_neighbour_is_a_new_track(tracker: BeltTracker) -> None:
    see(tracker, frame_id=100, bbox=(1000.0, 1180.0, 1300.0, 1480.0))
    see(tracker, frame_id=100, bbox=(1150.0, 1180.0, 1450.0, 1480.0))
    assert len(tracker.active()) == 2


def test_track_is_compared_with_its_latest_view(tracker: BeltTracker) -> None:
    # The views at frames 2 and 150 share no belt area, but each shares some with frame 100.
    for frame_id in (2, 100, 150):
        look(tracker, COPPER, frame_id)
    (track,) = tracker.active()
    assert track.age_frames == 3
