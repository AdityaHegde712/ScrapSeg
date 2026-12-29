"""Tests for the scorer."""

from __future__ import annotations

from dataclasses import replace

import pytest

from sim_scenarios import COPPER
from scrapseg.contracts import CrossingTruth
from scrapseg.mock import MockPiece, mock_truth
from scrapseg.replay.workload import BeltRun, Workload
from scrapseg.sim.config import SimConfig
from scrapseg.sim.ejector import Pulse
from scrapseg.sim.scorer import CrossingOutcome, Outcome, score, summarize

CONFIG = SimConfig()
ONE_BELT = Workload([BeltRun("a", "r1", 0, 200)], CONFIG)
(TRUTH,) = mock_truth("r1", [COPPER], CONFIG)
# At the nozzles the piece spans 1_719_334_719 to 1_922_037_422 ns.
FULL_PULSE = Pulse("a:1", "a", 41, 54, 1_714_334_719, 1_927_037_422)


def outcome(class_result: Outcome, count: int) -> list[CrossingOutcome]:
    return [CrossingOutcome("a", f"e{i}", f"p{i}", "", class_result, 0.0) for i in range(count)]


def test_pulse_on_one_belt_does_not_eject_on_another() -> None:
    # Both belts start together, so only the stream tells the pieces apart.
    belts = Workload([BeltRun("a", "r1", 0, 200), BeltRun("b", "r1", 0, 200)], CONFIG)
    outcomes = score(belts, [TRUTH], [FULL_PULSE], CONFIG)
    assert [(o.stream_id, o.outcome.value) for o in outcomes] == [
        ("a", "recovered"),
        ("b", "missed"),
    ]
    assert len({o.piece_id for o in outcomes}) == 1


def test_belt_start_time_shifts_the_crossing() -> None:
    late_belt = Workload([BeltRun("a", "r1", 1_000_000_000, 200)], CONFIG)
    shifted = replace(FULL_PULSE, open_ns=2_714_334_719, close_ns=2_927_037_422)
    assert score(late_belt, [TRUTH], [FULL_PULSE], CONFIG)[0].coverage == 0.0
    assert score(late_belt, [TRUTH], [shifted], CONFIG)[0].coverage == pytest.approx(1.0)


def test_overlapping_pulses_are_not_counted_twice() -> None:
    # The same pulse, open for the first 40% of the piece, sent twice.
    first_40_percent = replace(FULL_PULSE, close_ns=1_800_415_800)
    (result,) = score(ONE_BELT, [TRUTH], [first_40_percent, first_40_percent], CONFIG)
    assert result.coverage == pytest.approx(0.4, abs=0.001)
    assert result.outcome is Outcome.MISSED


def test_separate_pulses_add_up() -> None:
    # First 40%, plus the last 40%.
    first = replace(FULL_PULSE, close_ns=1_800_415_800)
    last = replace(FULL_PULSE, open_ns=1_840_956_341)
    (result,) = score(ONE_BELT, [TRUTH], [last, first], CONFIG)
    assert result.coverage == pytest.approx(0.8, abs=0.001)
    assert result.outcome is Outcome.RECOVERED


def test_coverage_counts_only_the_lanes_that_fired() -> None:
    # Nozzles 41 to 47 end at 1152 px, so they cover 152 of the piece's 300 px.
    (result,) = score(ONE_BELT, [TRUTH], [replace(FULL_PULSE, last_nozzle=47)], CONFIG)
    assert result.coverage == pytest.approx(152 / 300)


def test_steel_is_passed_or_lost() -> None:
    steel = replace(TRUTH, class_name="steel")
    assert score(ONE_BELT, [steel], [], CONFIG)[0].outcome is Outcome.PASSED
    assert score(ONE_BELT, [steel], [FULL_PULSE], CONFIG)[0].outcome is Outcome.LOST


def test_truth_for_another_run_is_ignored() -> None:
    assert score(ONE_BELT, mock_truth("r2", [COPPER], CONFIG), [], CONFIG) == ()


def test_every_crossing_gets_one_outcome() -> None:
    pieces = [MockPiece(f"p{i}", "copper", 100.0 * i, 100.0 * i + 50, 80.0, i) for i in range(9)]
    belts = Workload([BeltRun(s, "r1", 0, 10) for s in "abc"], CONFIG)
    outcomes = score(belts, mock_truth("r1", pieces, CONFIG), [], CONFIG)
    assert len(outcomes) == 27
    assert len({(o.stream_id, o.event_id) for o in outcomes}) == 27


def test_rates_from_counts() -> None:
    summary = summarize(
        outcome(Outcome.RECOVERED, 3)
        + outcome(Outcome.MISSED, 1)
        + outcome(Outcome.PASSED, 8)
        + outcome(Outcome.LOST, 2)
    )
    assert (summary.copper_recovery, summary.iron_lost, summary.purity) == (0.75, 0.2, 0.6)


def test_no_pieces_gives_none_not_an_error() -> None:
    summary = summarize(())
    assert (summary.copper_recovery, summary.iron_lost, summary.purity) == (None, None, None)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (replace(TRUTH, enter_ns=None), "enter_ns"),
        (replace(TRUTH, exit_ns=None), "exit_ns"),
        (replace(TRUTH, exit_ns=TRUTH.enter_ns), "size"),
        (replace(TRUTH, lane_extent_px=(5.0, 5.0)), "size"),
        (replace(TRUTH, piece_id=""), "piece_id"),
        (replace(TRUTH, class_name="brass"), "class_name"),
    ],
)
def test_incomplete_truth_is_an_error(bad: CrossingTruth, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        score(ONE_BELT, [bad], [], CONFIG)


def test_repeated_event_id_is_an_error() -> None:
    with pytest.raises(ValueError, match="event_id"):
        score(ONE_BELT, [TRUTH, TRUTH], [], CONFIG)
