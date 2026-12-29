"""Tests for made-up pieces."""

from __future__ import annotations

from dataclasses import replace

import pytest

import sim_scenarios  # noqa: F401  (puts src on sys.path)
from scrapseg.contracts import Frame, InstanceObservation
from scrapseg.mock import MockBackend, MockPiece, mock_truth
from scrapseg.sim.config import SimConfig

COPPER = MockPiece("cu1", "copper", 1000.0, 1300.0, 300.0, 0)


def predict(
    piece: MockPiece,
    frame_id: int,
    kind: str,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[InstanceObservation, ...]:
    # The belt starts at 7 s, so a mock that used absolute time would fail.
    frame = Frame("a", frame_id, 7_000_000_000 + frame_id * 10_000_000, "", 3840, 2160)
    return MockBackend({"r1": [piece]}, SimConfig()).predict("r1", frame, kind, roi)


def test_box_position_in_frame_100() -> None:
    # Frame 100 is 1 s in, so the front edge is at 14.8 * 100 = 1480.
    (obs,) = predict(COPPER, frame_id=100, kind="frame_640")
    assert obs.bbox_xyxy_px == pytest.approx((1000.0, 1180.0, 1300.0, 1480.0))
    assert (obs.class_id, obs.class_name, obs.confidence) == (1, "copper", 1.0)


def test_entering_piece_is_cut_at_the_top_edge() -> None:
    (obs,) = predict(COPPER, frame_id=10, kind="frame_640")
    assert obs.bbox_xyxy_px == pytest.approx((1000.0, 0.0, 1300.0, 148.0))


def test_piece_out_of_view_gives_nothing() -> None:
    assert predict(COPPER, frame_id=170, kind="frame_640") == ()


def test_split_piece_gives_two_halves() -> None:
    halves = predict(replace(COPPER, split=True), frame_id=100, kind="frame_640")
    assert [(o.bbox_xyxy_px[0], o.bbox_xyxy_px[2]) for o in halves] == [
        (1000.0, 1150.0),
        (1150.0, 1300.0),
    ]


def test_tile_row_gives_one_cut_box_per_tile_touched() -> None:
    # The row covers y 960 to 1600. Tiles at x 480 (to 1120) and x 960 both see the piece.
    seen = predict(COPPER, frame_id=100, kind="tile_row", roi=(0, 960, 3840, 1600))
    assert [(o.source_tile, o.bbox_xyxy_px) for o in seen] == [
        ("x480_y960", pytest.approx((1000.0, 1180.0, 1120.0, 1480.0))),
        ("x960_y960", pytest.approx((1000.0, 1180.0, 1300.0, 1480.0))),
    ]


def test_truth_times_at_the_image_edge() -> None:
    (truth,) = mock_truth("r1", [COPPER], SimConfig())
    assert (truth.enter_ns, truth.crossing_ns, truth.exit_ns) == (
        1_459_459_459,
        1_560_810_811,
        1_662_162_162,
    )
    assert truth.lane_extent_px == (1000.0, 1300.0)
    assert (truth.event_id, truth.piece_id) == ("r1:cu1", "cu1")
