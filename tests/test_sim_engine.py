"""Tests for the event loop, GPU worker and gate."""

from __future__ import annotations

import pytest

from sim_scenarios import EmptyBackend, random_script, request, run_script
from scrapseg.contracts import (
    EvidenceRequest,
    Frame,
    InstanceObservation,
    ResourceSnapshot,
    TrackState,
)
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
