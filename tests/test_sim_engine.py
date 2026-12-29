"""Tests for the event loop, GPU worker and gate."""

from __future__ import annotations

import random

import pytest

from sim_scenarios import (
    COPPER,
    DURATIONS,
    EmptyBackend,
    request,
    random_script,
    run_script,
)
from scrapseg.contracts import (
    EvidenceRequest,
    Frame,
    InstanceObservation,
    ResourceSnapshot,
    TrackState,
)
from scrapseg.mock import MockBackend, MockPiece
from scrapseg.policy.base import ScriptedPolicy
from scrapseg.replay.latency import FixedLatency
from scrapseg.replay.workload import BeltRun, Workload
from scrapseg.runtime import ComputeAdmissionGate
from scrapseg.sim.config import SimConfig
from scrapseg.sim.engine import Simulator

TWO_BELTS: tuple[BeltRun, ...] = (
    BeltRun("a", "r1", 0, 200),
    BeltRun("b", "r1", 1_000_000_000, 200),
)


def test_gate_prediction_equals_real_finish_with_fixed_times() -> None:
    result = run_script(random_script())
    predicted = {
        r["request_id"]: r["predicted_ready_ns"]
        for r in result.log.records()
        if r["event"] == "admission" and r["accepted"]
    }
    finished = {
        r["request_id"]: r["time_ns"] for r in result.log.records() if r["event"] == "job_finish"
    }
    assert len(predicted) > 20
    assert predicted == finished


def test_every_accepted_job_finishes_once() -> None:
    result = run_script(random_script())
    accepted = [
        r["request_id"]
        for r in result.log.records()
        if r["event"] == "admission" and r["accepted"]
    ]
    assert sorted(e.request_id for e in result.evidence) == sorted(accepted)


def test_waiting_job_uses_newest_frame_when_it_starts() -> None:
    # Both are requested at 0. The first runs 14 ms, so the second starts at
    # 14 ms and uses frame 1, captured at 10 ms.
    result = run_script([(0, request("r1", "frame_640")), (0, request("r2", "frame_640"))])
    assert [e.observed_ns for e in result.evidence] == [0, 10_000_000]
    assert [e.available_ns for e in result.evidence] == [14_000_000, 28_000_000]


def test_engine_sets_stream_and_finish_time_on_observations() -> None:
    class CarelessBackend(EmptyBackend):
        def predict(
            self,
            run_id: str,
            frame: Frame,
            job_kind: str,
            roi_xyxy_px: tuple[int, int, int, int] | None,
        ) -> tuple[InstanceObservation, ...]:
            return (InstanceObservation("wrong", 0, 1, "copper", 1.0, (0.0, 0.0, 9.0, 9.0)),)

    result = run_script([(0, request("r1", "frame_640"))], backend=CarelessBackend())
    (obs,) = result.evidence[0].observations
    assert (obs.stream_id, obs.inference_end_ns) == ("a", 14_000_000)


def test_policy_is_asked_once_per_timestamp() -> None:
    # Jobs of 10 ms finish exactly when frames arrive; both belts also share frame times.
    class CountingPolicy(ScriptedPolicy):
        def __init__(self) -> None:
            super().__init__([(0, request("r1", "tile_1"))])
            self.asked: list[int] = []

        def propose(
            self, now_ns: int, tracks: tuple[TrackState, ...], resources: ResourceSnapshot
        ) -> list[EvidenceRequest]:
            self.asked.append(now_ns)
            return super().propose(now_ns, tracks, resources)

    config = SimConfig()
    policy = CountingPolicy()
    Simulator(
        Workload([BeltRun("a", "r1", 0, 3), BeltRun("b", "r1", 0, 3)], config),
        policy,
        ComputeAdmissionGate(),
        EmptyBackend(),
        FixedLatency({"tile_1": 10_000_000}),
        config,
    ).run()
    assert policy.asked == [0, 10_000_000, 20_000_000]


def test_reused_request_id_is_an_error() -> None:
    with pytest.raises(ValueError, match="request_id"):
        run_script(
            [(0, request("r1", "frame_640")), (50_000_000, request("r1", "frame_640"))]
        )


def test_unknown_belt_is_an_error() -> None:
    with pytest.raises(ValueError, match="stream_id"):
        run_script([(0, request("r1", "frame_640", stream_id="z"))])


def test_tile_off_the_grid_is_an_error() -> None:
    with pytest.raises(ValueError, match="grid"):
        run_script([(0, request("r1", "tile_1", roi=(10, 0, 650, 640)))])


def test_request_before_first_frame_is_logged_not_run() -> None:
    result = run_script([(0, request("r1", "frame_640", stream_id="b"))], belts=TWO_BELTS)
    assert result.evidence == ()
    assert result.log.records()[0]["reason"] == "no_frame"


def test_too_many_events_stops_the_run() -> None:
    with pytest.raises(RuntimeError, match="max_events"):
        run_script([], max_events=10)  # 200 frames is already more than 10 events


def test_a_simulator_runs_only_once() -> None:
    # The gate keeps its history, so a second run would not start fresh.
    config = SimConfig()
    simulator = Simulator(
        Workload([BeltRun("a", "r1", 0, 1)], config),
        ScriptedPolicy([]),
        ComputeAdmissionGate(),
        EmptyBackend(),
        FixedLatency({}),
        config,
    )
    simulator.run()
    with pytest.raises(RuntimeError, match="once"):
        simulator.run()


class BusyPolicy:
    """Asks for a full frame whenever the GPU is free."""

    def __init__(self) -> None:
        self.asked: int = 0
        self.tracks_seen: list[tuple[TrackState, ...]] = []

    def propose(
        self, now_ns: int, tracks: tuple[TrackState, ...], resources: ResourceSnapshot
    ) -> list[EvidenceRequest]:
        self.tracks_seen.append(tracks)
        if resources.worker_free_ns > now_ns:
            return []
        self.asked += 1
        return [request(f"busy{self.asked}", "frame_640")]


def test_policy_that_keeps_the_gpu_busy_finishes() -> None:
    # The last of 200 frames is captured at 1.99 s, so the run ends at 2.0 s.
    result = run_script([], policy=BusyPolicy(), max_events=10_000)
    records = result.log.records()
    assert max(r["time_ns"] for r in records if r["event"] == "job_start") < 2_000_000_000
    assert records[-1]["reason"] == "run_ended"


def test_ended_belt_is_refused_while_another_runs() -> None:
    script = [
        (1_999_999_999, request("just_in_time", "frame_640")),
        (2_100_000_000, request("too_late", "frame_640")),
        (2_100_000_000, request("other_belt", "frame_640", stream_id="b")),
    ]
    result = run_script(script[1:], belts=TWO_BELTS)
    assert [e.request_id for e in result.evidence] == ["other_belt"]
    # Frames arrive every 10 ms, so the first tick after 1.989 s is still inside the run.
    inside = run_script([(1_989_000_000, script[0][1])], belts=TWO_BELTS)
    assert [e.request_id for e in inside.evidence] == ["just_in_time"]


def test_policy_sees_the_open_tracks() -> None:
    policy = BusyPolicy()
    run_script([], policy=policy, backend=MockBackend({"r1": [COPPER]}, SimConfig()))
    seen = [tracks for tracks in policy.tracks_seen if tracks]
    assert {t.track_id for tracks in seen for t in tracks} == {1}
    assert policy.tracks_seen[-1] == ()  # committed tracks are no longer offered


def random_tile_request(rng: random.Random, req_id: str) -> EvidenceRequest:
    kind = rng.choice(list(DURATIONS))
    x0, y0 = 160 * rng.randrange(21), rng.choice([*range(0, 1521, 160), 1520])
    roi = {
        "tile_1": (x0, y0, x0 + 640, y0 + 640),
        "tile_row": (0, y0, 3840, y0 + 640),
    }.get(kind)
    return request(req_id, kind, roi=roi)


@pytest.mark.parametrize("seed", range(40))
def test_random_pieces_and_jobs_give_each_track_one_commit(seed: int) -> None:
    rng = random.Random(seed)
    pieces = []
    for i in range(20):
        x1, width = rng.uniform(0, 3300), rng.uniform(30, 500)
        enter_ns = rng.randrange(-1_200_000_000, 1_200_000_000)
        name = rng.choice(["copper", "steel"])
        pieces.append(MockPiece(f"p{i}", name, x1, x1 + width, rng.uniform(30, 900), enter_ns))
    requests = [random_tile_request(rng, f"r{i}") for i in range(150)]
    script = [(rng.randrange(2_000_000_000), r) for r in requests]
    result = run_script(script, backend=MockBackend({"r1": pieces}, SimConfig()))
    committed = [r["track_id"] for r in result.log.records() if r["event"] == "commit"]
    assert committed
    assert sorted(committed) == list(range(1, len(committed) + 1))
