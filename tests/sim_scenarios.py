"""Shared simulator scenarios for tests."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path
import random
import sys

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.contracts import EvidenceRequest, Frame, InstanceObservation
from scrapseg.mock import MockBackend, MockPiece, mock_truth
from scrapseg.policy.base import EvidencePolicy, ScriptedPolicy
from scrapseg.replay.latency import FixedLatency, LatencyModel
from scrapseg.replay.workload import BeltRun, Workload
from scrapseg.runtime import ComputeAdmissionGate
from scrapseg.sim.config import SimConfig
from scrapseg.sim.engine import PredictionBackend, SimResult, Simulator
from scrapseg.sim.scorer import ScoreSummary, score, summarize

# Round test values, not measurements.
DURATIONS: dict[str, int] = {
    "frame_640": 14_000_000,
    "tile_1": 5_000_000,
    "tile_row": 29_000_000,
    "tiles_all": 115_000_000,
}
ROIS: dict[str, tuple[int, int, int, int] | None] = {
    "frame_640": None,
    "tile_1": (0, 0, 640, 640),
    "tile_row": (0, 0, 3840, 640),
    "tiles_all": None,
}
ONE_BELT: tuple[BeltRun, ...] = (BeltRun("a", "r1", 0, 200),)
COPPER: MockPiece = MockPiece("cu1", "copper", 1000.0, 1300.0, 300.0, 0)

Script = Sequence[tuple[int, EvidenceRequest]]


class EmptyBackend:
    def predict(
        self,
        run_id: str,
        frame: Frame,
        job_kind: str,
        roi_xyxy_px: tuple[int, int, int, int] | None,
    ) -> tuple[InstanceObservation, ...]:
        return ()


def request(
    req_id: str,
    kind: str,
    roi: tuple[int, int, int, int] | None = None,
    stream_id: str = "a",
    latest_ready_ns: int = 10**12,
) -> EvidenceRequest:
    return EvidenceRequest(
        stream_id=stream_id,
        request_id=req_id,
        scope="frame",
        track_ids=(),
        kind="discovery",
        job_kind=kind,
        reason="test",
        expected_gain=1.0,
        estimated_cost_ns=DURATIONS[kind],
        latest_ready_ns=latest_ready_ns,
        roi_xyxy_px=roi if roi is not None else ROIS[kind],
    )


def random_script(
    count: int = 200, seed: int = 0, stream_ids: Sequence[str] = ("a",)
) -> list[tuple[int, EvidenceRequest]]:
    """Random job kinds at random times from 0 to 1.5 s."""
    rng: random.Random = random.Random(seed)
    return [
        (
            rng.randrange(1_500_000_000),
            request(f"r{i}", rng.choice(list(DURATIONS)), stream_id=rng.choice(stream_ids)),
        )
        for i in range(count)
    ]


def run_script(
    script: Script,
    belts: Sequence[BeltRun] = ONE_BELT,
    backend: PredictionBackend | None = None,
    latency: LatencyModel | None = None,
    max_events: int = 5_000_000,
    policy: EvidencePolicy | None = None,
    config: SimConfig = SimConfig(),
) -> SimResult:
    return Simulator(
        workload=Workload(belts, config),
        policy=policy or ScriptedPolicy(script),
        gate=ComputeAdmissionGate(default_service_ns_by_kind=DURATIONS),
        backend=backend or EmptyBackend(),
        latency=latency or FixedLatency(DURATIONS),
        config=config,
        max_events=max_events,
    ).run()


def simulate(pieces: Sequence[MockPiece], duration_ns: int = 14_000_000) -> SimResult:
    """One full-frame look at the frame captured at 1.0 s."""
    return run_script(
        [(1_000_000_000, request("look", "frame_640"))],
        backend=MockBackend({"r1": pieces}, SimConfig()),
        latency=FixedLatency({"frame_640": duration_ns}),
    )


def simulate_and_score(
    pieces: Sequence[MockPiece], duration_ns: int = 14_000_000
) -> ScoreSummary:
    config: SimConfig = SimConfig()
    pulses = simulate(pieces, duration_ns).pulses
    truth = mock_truth("r1", pieces, config)
    return summarize(score(Workload(ONE_BELT, config), truth, pulses, config))


def two_belt_result() -> SimResult:
    """Two belts and 40 random requests, for comparing logs between processes."""
    pieces: list[MockPiece] = [
        MockPiece(
            f"p{i}",
            "copper" if i % 2 == 0 else "steel",
            300.0 * i + 100.0,
            300.0 * i + 300.0,
            200.0,
            -1_200_000_000 + 200_000_000 * i,
        )
        for i in range(10)
    ]
    return run_script(
        random_script(count=40, seed=3, stream_ids=("a", "b")),
        belts=(BeltRun("a", "r1", 0, 200), BeltRun("b", "r1", 250_000_000, 200)),
        backend=MockBackend({"r1": pieces}, SimConfig()),
    )


if __name__ == "__main__":
    print(hashlib.sha256(two_belt_result().log.to_bytes()).hexdigest())
