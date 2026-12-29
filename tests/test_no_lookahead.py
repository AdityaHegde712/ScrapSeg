"""Tests that nothing sees the future or the truth early."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from sim_scenarios import DURATIONS, SRC_DIR, random_script, request, run_script
from scrapseg.contracts import (
    EvidenceRequest,
    Frame,
    InstanceObservation,
    ResourceSnapshot,
    TrackState,
)
from scrapseg.mock import MockBackend, MockPiece
from scrapseg.replay.latency import FixedLatency
from scrapseg.runtime.tiler import snap_roi_origin
from scrapseg.sim.config import SimConfig

CUT_NS = 700_000_000
# Entering from 1.2 s before the run, so some commits fall before the cut and some after.
PIECES: list[MockPiece] = [
    MockPiece(
        f"p{i}",
        "copper" if i % 2 == 0 else "steel",
        300.0 * i + 100.0,
        300.0 * i + 300.0,
        200.0,
        -1_200_000_000 + 100_000_000 * i,
    )
    for i in range(10)
]
PACKAGE_DIR: Path = SRC_DIR / "scrapseg"
MODULES: list[Path] = sorted(
    path
    for folder in ("sim", "policy", "replay")
    for path in (PACKAGE_DIR / folder).glob("*.py")
    if path.name != "scorer.py"
)


class SlowerAfterCut(FixedLatency):
    def duration_ns(self, job_kind: str, start_ns: int) -> int:
        return super().duration_ns(job_kind, start_ns) * (2 if start_ns >= CUT_NS else 1)


class BlindAfterCut:
    def __init__(self, inner: MockBackend) -> None:
        self._inner = inner

    def predict(
        self,
        run_id: str,
        frame: Frame,
        job_kind: str,
        roi_xyxy_px: tuple[int, int, int, int] | None,
    ) -> tuple[InstanceObservation, ...]:
        if frame.capture_time_ns >= CUT_NS:
            return ()
        return self._inner.predict(run_id, frame, job_kind, roi_xyxy_px)


def test_changing_the_future_does_not_change_the_past() -> None:
    backend = MockBackend({"r1": PIECES}, SimConfig())
    normal = run_script(random_script(), backend=backend)
    changed = run_script(
        random_script(), backend=BlindAfterCut(backend), latency=SlowerAfterCut(DURATIONS)
    )
    before = [r for r in normal.log.records() if r["time_ns"] < CUT_NS]
    commits = [r["time_ns"] for r in normal.log.records() if r["event"] == "commit"]
    assert min(commits) < CUT_NS < max(commits)
    assert before == [r for r in changed.log.records() if r["time_ns"] < CUT_NS]
    assert normal.log.to_bytes() != changed.log.to_bytes()  # the change had an effect


class TrackReadingPolicy:
    """Looks at the oldest open track through one tile, or at the whole frame if there is none."""

    def __init__(self) -> None:
        self.inputs: list[tuple[int, str]] = []
        self.jobs: list[str] = []

    def propose(
        self, now_ns: int, tracks: tuple[TrackState, ...], resources: ResourceSnapshot
    ) -> list[EvidenceRequest]:
        self.inputs.append((now_ns, repr((tracks, resources))))
        if resources.worker_free_ns > now_ns:
            return []
        kind, roi = "frame_640", None
        if tracks and len(self.jobs) % 3:
            x, belt_y = tracks[0].position
            y = belt_y + 14.8 * now_ns / 10_000_000
            x0, y0 = snap_roi_origin(x, y, 3840, 2160)
            kind, roi = "tile_1", (x0, y0, x0 + 640, y0 + 640)
        self.jobs.append(kind)
        return [request(f"job{len(self.jobs)}", kind, roi=roi)]


def test_policy_that_reads_tracks_sees_nothing_early() -> None:
    backend = MockBackend({"r1": PIECES}, SimConfig())
    policy, changed_policy = TrackReadingPolicy(), TrackReadingPolicy()
    normal = run_script([], backend=backend, policy=policy)
    changed = run_script(
        [],
        backend=BlindAfterCut(backend),
        latency=SlowerAfterCut(DURATIONS),
        policy=changed_policy,
    )
    assert set(policy.jobs) == {"frame_640", "tile_1"}
    before = [entry for entry in policy.inputs if entry[0] < CUT_NS]
    assert before == [entry for entry in changed_policy.inputs if entry[0] < CUT_NS]
    assert policy.inputs != changed_policy.inputs
    log_before = [r for r in normal.log.records() if r["time_ns"] < CUT_NS]
    assert log_before == [r for r in changed.log.records() if r["time_ns"] < CUT_NS]


def test_a_started_job_does_not_reveal_its_duration() -> None:
    starts = [r for r in run_script(random_script()).log.records() if r["event"] == "job_start"]
    assert starts
    assert not {"duration_ns", "finish_ns", "actual_cost_ns"} & set().union(*starts)


def imported_names(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: use absolute imports so this check can see them"
            names.add(str(node.module))
            for alias in node.names:
                names.update({alias.name, f"{node.module}.{alias.name}"})
    return names


@pytest.mark.parametrize("path", MODULES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_only_the_scorer_can_see_truth(path: Path) -> None:
    hidden = {"CrossingTruth", "scrapseg.mock", "scrapseg.sim.scorer", "scrapseg.data.ledger"}
    assert not hidden & imported_names(path)
