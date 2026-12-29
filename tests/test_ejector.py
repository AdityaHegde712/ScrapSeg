"""Tests for the commit rule and ejector."""

from __future__ import annotations

from dataclasses import replace

import pytest

from sim_scenarios import COPPER, request, run_script, simulate, simulate_and_score
from scrapseg.contracts import Frame, InstanceObservation, SortTarget, TrackState
from scrapseg.mock import MockBackend
from scrapseg.replay.latency import FixedLatency
from scrapseg.sim.config import SimConfig
from scrapseg.sim.ejector import Ejector, Pulse, make_target, plan_pulse, should_eject
from scrapseg.sim.engine import SimResult


def commits(result: SimResult) -> list[dict[str, object]]:
    return [r for r in result.log.records() if r["event"] == "commit"]


def track(
    copper: float = 1.0, steel: float = 0.0, x1: float = 1000.0, x2: float = 1300.0
) -> TrackState:
    return TrackState(
        stream_id="a",
        track_id=7,
        last_seen_ns=0,
        class_evidence={"copper": copper, "steel": steel},
        bbox_xyxy_px=(x1, -300.0, x2, 0.0),
        coordinate_frame="belt_px",
        position=((x1 + x2) / 2, -150.0),
        velocity=(0.0, 0.0),
        uncertainty=0.0,
    )


def command(command_id: str, deadline_ns: int) -> tuple[SortTarget, Pulse]:
    target = SortTarget(
        "a", command_id, 1, "copper", "belt_px", (0.0, 0.0), 0, deadline_ns, 1.0, "commit-v1"
    )
    return target, Pulse(command_id, "a", 0, 0, deadline_ns + 40, deadline_ns + 50)


def spaced(
    command_id: str, open_ns: int, close_ns: int, nozzles: tuple[int, int] = (0, 0), stream: str = "a"
) -> tuple[SortTarget, Pulse]:
    """A command for chosen nozzles and times, due 40 ns before the valves open."""
    target, _ = command(command_id, deadline_ns=open_ns - 40)
    return replace(target, stream_id=stream), Pulse(command_id, stream, *nozzles, open_ns, close_ns)


def test_pulse_matches_design_example() -> None:
    result = simulate([COPPER])
    (pulse,) = result.pulses
    assert (pulse.command_id, pulse.stream_id) == ("a:1", "a")
    assert (pulse.first_nozzle, pulse.last_nozzle) == (41, 54)
    assert (pulse.open_ns, pulse.close_ns) == (1_714_334_719, 1_927_037_422)
    (logged,) = [r for r in result.log.records() if r["event"] == "pulse"]
    assert logged["time_ns"] == 1_714_334_719


def test_nozzles_stay_within_the_bar() -> None:
    pulse = plan_pulse(track(x1=-30.0, x2=3900.0), SimConfig())
    assert (pulse.first_nozzle, pulse.last_nozzle) == (0, 159)


@pytest.mark.parametrize(
    ("copper", "steel", "expected"),
    [(0.5, 0.4, True), (0.49, 0.1, False), (0.5, 0.5, False), (0.6, 0.7, False)],
)
def test_commit_rule(copper: float, steel: float, expected: bool) -> None:
    assert should_eject(track(copper, steel)) is expected


def test_target_carries_the_deadline_and_copper_score() -> None:
    target = make_target(track(copper=0.8), now_ns=5, config=SimConfig())
    assert (target.command_id, target.track_id, target.destination) == ("a:7", 7, "copper")
    assert (target.earliest_time_ns, target.deadline_ns) == (5, 1_674_334_719)
    assert (target.confidence, target.target_position) == (0.8, (1150.0, -150.0))


def test_commit_happens_at_the_deadline() -> None:
    (commit,) = commits(simulate([COPPER]))
    assert (commit["time_ns"], commit["decision"], commit["late"]) == (
        1_674_334_719,
        "eject",
        False,
    )


@pytest.mark.parametrize(("duration_ns", "pulse_count"), [(674_334_719, 1), (674_334_720, 0)])
def test_result_counts_only_up_to_the_deadline(duration_ns: int, pulse_count: int) -> None:
    result = simulate([COPPER], duration_ns=duration_ns)
    assert len(result.pulses) == pulse_count
    assert [c["late"] for c in commits(result)] == [pulse_count == 0]


def test_first_seen_after_deadline_is_logged_as_late() -> None:
    (commit,) = commits(simulate([COPPER], duration_ns=700_000_000))
    assert (commit["time_ns"], commit["late"]) == (1_700_000_000, True)


def test_steel_is_passed() -> None:
    result = simulate([replace(COPPER, class_name="steel")])
    assert result.pulses == ()
    assert [c["decision"] for c in commits(result)] == ["pass"]


def test_many_looks_give_one_commit() -> None:
    # Looks at 0.5, 1.0, 1.4 and 1.66 s; the last result arrives after the commit.
    times = (500_000_000, 1_000_000_000, 1_400_000_000, 1_660_000_000)
    result = run_script(
        [(t, request(f"look{t}", "frame_640")) for t in times],
        backend=MockBackend({"r1": [COPPER]}, SimConfig()),
        latency=FixedLatency({"frame_640": 14_400_000}),
    )
    assert len(result.evidence) == 4
    assert [c["time_ns"] for c in commits(result)] == [1_674_334_719]
    assert len(result.pulses) == 1


def test_a_later_look_can_move_the_deadline() -> None:
    class CorrectedBackend:
        """The second look puts the front edge 20 px further back."""

        def predict(
            self,
            run_id: str,
            frame: Frame,
            job_kind: str,
            roi_xyxy_px: tuple[int, int, int, int] | None,
        ) -> tuple[InstanceObservation, ...]:
            front = 14.8 * frame.frame_id - (20.0 if frame.frame_id > 100 else 0.0)
            box = (1000.0, 14.8 * frame.frame_id - 300.0, 1300.0, front)
            return (InstanceObservation("a", frame.frame_id, 1, "copper", 1.0, box),)

    result = run_script(
        [
            (1_000_000_000, request("r1", "frame_640")),
            (1_100_000_000, request("r2", "frame_640")),
        ],
        backend=CorrectedBackend(),
    )
    assert [c["time_ns"] for c in commits(result)] == [1_687_848_233]


def test_dispatch_is_earliest_deadline_first() -> None:
    ejector = Ejector(cooldown_ns=0)
    results = ejector.dispatch([command("b", deadline_ns=20), command("a", deadline_ns=10)], now_ns=0)
    assert [r.command_id for r in results] == ["a", "b"]
    assert [p.command_id for p in ejector.pulses] == ["a", "b"]


def test_late_command_fires_nothing() -> None:
    ejector = Ejector(cooldown_ns=0)
    (on_time,) = ejector.dispatch([command("a", deadline_ns=10)], now_ns=10)
    (late,) = ejector.dispatch([command("b", deadline_ns=10)], now_ns=11)
    assert on_time.success
    assert (late.success, late.failure_reason) == (False, "late")
    assert [p.command_id for p in ejector.pulses] == ["a"]


def test_better_look_after_the_new_deadline_still_fires() -> None:
    """A valid plan must not be lost because a late look moves the front edge forward."""

    class SharperBackend:
        """The second look puts the front edge 2 px further forward."""

        def predict(
            self,
            run_id: str,
            frame: Frame,
            job_kind: str,
            roi_xyxy_px: tuple[int, int, int, int] | None,
        ) -> tuple[InstanceObservation, ...]:
            front = 14.8 * frame.frame_id + (2.0 if frame.frame_id > 100 else 0.0)
            box = (1000.0, 14.8 * frame.frame_id - 300.0, 1300.0, front)
            return (InstanceObservation("a", frame.frame_id, 1, "copper", 1.0, box),)

    # The deadline is 1.674335 s. The second result arrives at 1.674 s and moves it to 1.672983 s.
    result = run_script(
        [
            (1_000_000_000, request("r1", "frame_640")),
            (1_400_000_000, request("r2", "tiles_all")),
        ],
        backend=SharperBackend(),
        latency=FixedLatency({"frame_640": 14_000_000, "tiles_all": 274_000_000}),
    )
    (commit,) = commits(result)
    assert (commit["time_ns"], commit["decision"], commit["late"]) == (
        1_674_000_000,
        "eject",
        False,
    )
    (pulse,) = result.pulses
    assert pulse.open_ns == 1_714_000_000  # 40 ms after the command, the soonest possible


def test_late_look_at_a_passed_piece_is_not_a_new_track() -> None:
    # Frame 165 still shows the piece's back edge, but its result arrives at 1.95 s,
    # after the piece passed the nozzles at 1.922 s.
    result = run_script(
        [
            (1_000_000_000, request("r1", "frame_640")),
            (1_650_000_000, request("r2", "tiles_all")),
        ],
        backend=MockBackend({"r1": [COPPER]}, SimConfig()),
        latency=FixedLatency({"frame_640": 14_000_000, "tiles_all": 300_000_000}),
    )
    assert [e.available_ns for e in result.evidence] == [1_014_000_000, 1_950_000_000]
    assert all(e.observations for e in result.evidence)
    assert len(commits(result)) == 1


def test_leftover_commit_for_a_dropped_track_is_ignored() -> None:
    """Each look may schedule a commit, and an old one can outlive its track."""
    # Belt position (back, front) of the box in each look, by frame.
    looks = {100: (-600.0, -300.0), 110: (-600.0, 0.0), 120: (-200.0, 0.0)}

    class RevisingBackend:
        def predict(
            self,
            run_id: str,
            frame: Frame,
            job_kind: str,
            roi_xyxy_px: tuple[int, int, int, int] | None,
        ) -> tuple[InstanceObservation, ...]:
            if frame.frame_id not in looks:
                return ()
            back, front = (y + 14.8 * frame.frame_id for y in looks[frame.frame_id])
            box = (1000.0, back, 1300.0, front)
            return (InstanceObservation("a", frame.frame_id, 1, "copper", 1.0, box),)

    # The first look schedules a commit at 1.877 s. The track commits at 1.674 s and is
    # dropped by the job that finishes at 1.874 s, because its back edge passed at 1.854 s.
    times = (1_000_000_000, 1_100_000_000, 1_200_000_000, 1_860_000_000)
    result = run_script(
        [(t, request(f"r{t}", "frame_640")) for t in times], backend=RevisingBackend()
    )
    assert result.evidence[-1].available_ns == 1_874_000_000
    assert [c["time_ns"] for c in commits(result)] == [1_674_334_719]


def test_simultaneous_conflict_goes_to_the_earliest_deadline() -> None:
    ejector = Ejector(cooldown_ns=5)
    later, earlier = spaced("later", 110, 210), spaced("earlier", 100, 200)
    won, lost = ejector.dispatch([later, earlier], now_ns=0)
    assert (won.command_id, won.success, won.failure_reason) == ("earlier", True, None)
    assert (lost.command_id, lost.success, lost.failure_reason) == ("later", False, "conflict")
    assert [p.command_id for p in ejector.pulses] == ["earlier"]
    assert ejector.blocked_by == {"later": "earlier"}


def test_earlier_reservation_blocks_a_later_command() -> None:
    ejector = Ejector(cooldown_ns=5)
    ejector.dispatch([spaced("first", 100, 200)], now_ns=0)
    (result,) = ejector.dispatch([spaced("second", 150, 250)], now_ns=90)
    assert (result.success, result.failure_reason, result.completion_time_ns) == (
        False,
        "conflict",
        90,
    )
    assert ejector.blocked_by == {"second": "first"}


@pytest.mark.parametrize(
    ("open_ns", "close_ns", "fires"),
    [(204, 300, False), (205, 300, True), (50, 96, False), (50, 95, True)],
)
def test_nozzle_needs_its_cooldown_between_pulses(open_ns: int, close_ns: int, fires: bool) -> None:
    ejector = Ejector(cooldown_ns=5)
    ejector.dispatch([spaced("first", 100, 200)], now_ns=0)
    (result,) = ejector.dispatch([spaced("second", open_ns, close_ns)], now_ns=0)
    assert result.success is fires


@pytest.mark.parametrize(
    ("nozzles", "stream", "fires"),
    [((4, 6), "a", False), ((5, 6), "a", True), ((4, 6), "b", True)],
)
def test_only_shared_nozzles_on_one_belt_conflict(
    nozzles: tuple[int, int], stream: str, fires: bool
) -> None:
    ejector = Ejector(cooldown_ns=5)
    ejector.dispatch([spaced("first", 100, 200, nozzles=(0, 4))], now_ns=0)
    (result,) = ejector.dispatch([spaced("second", 100, 200, nozzles, stream)], now_ns=0)
    assert result.success is fires


def test_rejected_commands_reserve_nothing() -> None:
    ejector = Ejector(cooldown_ns=5)
    results = ejector.dispatch(
        [
            spaced("late", 100, 400, nozzles=(0, 9)),  # due at 60
            spaced("first", 200, 300, nozzles=(0, 4)),
            spaced("blocked", 210, 310, nozzles=(4, 9)),
            spaced("free", 220, 320, nozzles=(5, 9)),  # shares nozzles only with "blocked"
        ],
        now_ns=61,
    )
    assert [r.failure_reason for r in results] == ["late", None, "conflict", None]
    assert ejector.blocked_by == {"blocked": "first"}


def test_cooldown_cannot_be_negative() -> None:
    with pytest.raises(ValueError, match="cooldown_ns"):
        Ejector(cooldown_ns=-1)


def test_conflict_in_a_run_is_logged_and_the_piece_is_missed() -> None:
    # Both pieces need nozzle 54 (1296 to 1320 px) at the same time.
    neighbour = replace(COPPER, piece_id="cu2", x1=1310.0, x2=1500.0)
    result = simulate([COPPER, neighbour])
    assert [p.command_id for p in result.pulses] == ["a:1"]
    (rejected,) = [r for r in result.log.records() if r["event"] == "command_rejected"]
    assert rejected == {
        "event": "command_rejected",
        "time_ns": 1_674_334_719,
        "stream_id": "a",
        "track_id": 2,
        "command_id": "a:2",
        "reason": "conflict",
        "blocked_by": "a:1",
    }
    summary = simulate_and_score([COPPER, neighbour])
    assert (summary.recovered, summary.missed) == (1, 1)


def test_late_command_in_a_run_is_logged_as_late() -> None:
    result = simulate([COPPER], duration_ns=700_000_000)
    (rejected,) = [r for r in result.log.records() if r["event"] == "command_rejected"]
    assert (rejected["command_id"], rejected["reason"], rejected["blocked_by"]) == (
        "a:1",
        "late",
        None,
    )


def test_cooldown_comes_from_the_config() -> None:
    # The second piece's valves open 6 ms after the first piece's valves close.
    follower = replace(COPPER, piece_id="cu2", enter_image_ns=218_702_703)
    script = [(1_300_000_000, request("look", "frame_640"))]
    backend = MockBackend({"r1": [COPPER, follower]}, SimConfig())
    counts = [
        len(run_script(script, backend=backend, config=SimConfig(nozzle_cooldown_ns=ns)).pulses)
        for ns in (5_000_000, 7_000_000)
    ]
    assert counts == [2, 1]
