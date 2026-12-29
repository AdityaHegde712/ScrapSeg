"""Tests that nothing sees the future or the truth early."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from sim_scenarios import DURATIONS, SRC_DIR, EmptyBackend, random_script, run_script
from scrapseg.contracts import Frame, InstanceObservation
from scrapseg.replay.latency import FixedLatency

CUT_NS = 700_000_000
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
    def __init__(self, inner: EmptyBackend) -> None:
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
    backend = EmptyBackend()
    normal = run_script(random_script(), backend=backend)
    changed = run_script(
        random_script(), backend=BlindAfterCut(backend), latency=SlowerAfterCut(DURATIONS)
    )
    before = [r for r in normal.log.records() if r["time_ns"] < CUT_NS]
    assert before
    assert before == [r for r in changed.log.records() if r["time_ns"] < CUT_NS]
    assert normal.log.to_bytes() != changed.log.to_bytes()  # the change had an effect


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
