"""Outcome scoring against the truth ledger.

This is the only simulator module that sees truth, and it runs after the
simulation ends. Pieces are counted, not tracks.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math

from scrapseg.contracts import CrossingTruth
from scrapseg.replay.workload import Workload
from scrapseg.sim.config import SimConfig
from scrapseg.sim.ejector import Pulse


class Outcome(str, Enum):
    RECOVERED = "recovered"  # copper, ejected
    MISSED = "missed"  # copper, not ejected
    PASSED = "passed"  # steel, not ejected
    LOST = "lost"  # steel, ejected


@dataclass(frozen=True)
class CrossingOutcome:
    stream_id: str
    event_id: str
    piece_id: str
    class_name: str
    outcome: Outcome
    coverage: float


@dataclass(frozen=True)
class ScoreSummary:
    recovered: int
    missed: int
    passed: int
    lost: int
    copper_recovery: float | None  # recovered / (recovered + missed)
    iron_lost: float | None  # lost / (lost + passed)
    purity: float | None  # recovered / (recovered + lost), by piece count


@dataclass(frozen=True)
class _Crossing:
    """A piece as a rectangle at the nozzles."""

    x1: float
    x2: float
    enter_ns: int
    exit_ns: int


# class name -> (outcome if ejected, outcome if not)
_OUTCOMES: dict[str, tuple[Outcome, Outcome]] = {
    "copper": (Outcome.RECOVERED, Outcome.MISSED),
    "steel": (Outcome.LOST, Outcome.PASSED),
}


def score(
    workload: Workload,
    truth: Sequence[CrossingTruth],
    pulses: Sequence[Pulse],
    config: SimConfig,
) -> tuple[CrossingOutcome, ...]:
    """One outcome per truth row, for every belt that runs it."""
    # Truth times are at the bottom edge of the image, from the start of the run.
    to_nozzles_ns: int = config.travel_ns(config.nozzle_offset_cm / config.cm_per_px)
    rows: list[tuple[CrossingTruth, _Crossing]] = _checked(truth)

    outcomes: list[CrossingOutcome] = []
    for belt in workload.belts:
        belt_pulses: list[Pulse] = [p for p in pulses if p.stream_id == belt.stream_id]
        shift_ns: int = belt.start_ns + to_nozzles_ns
        for row, at_edge in rows:
            if row.run_id != belt.run_id:
                continue
            crossing: _Crossing = _Crossing(
                at_edge.x1, at_edge.x2, at_edge.enter_ns + shift_ns, at_edge.exit_ns + shift_ns
            )
            coverage: float = _coverage(crossing, belt_pulses, config)
            if_ejected, if_not = _OUTCOMES[row.class_name]
            outcomes.append(
                CrossingOutcome(
                    stream_id=belt.stream_id,
                    event_id=row.event_id,
                    piece_id=row.piece_id,
                    class_name=row.class_name,
                    outcome=if_ejected if coverage >= config.eject_coverage else if_not,
                    coverage=coverage,
                )
            )
    return tuple(outcomes)


def summarize(outcomes: Sequence[CrossingOutcome]) -> ScoreSummary:
    counts: Counter[Outcome] = Counter(o.outcome for o in outcomes)
    recovered, missed = counts[Outcome.RECOVERED], counts[Outcome.MISSED]
    passed, lost = counts[Outcome.PASSED], counts[Outcome.LOST]
    return ScoreSummary(
        recovered=recovered,
        missed=missed,
        passed=passed,
        lost=lost,
        copper_recovery=_rate(recovered, recovered + missed),
        iron_lost=_rate(lost, lost + passed),
        purity=_rate(recovered, recovered + lost),
    )


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _checked(truth: Sequence[CrossingTruth]) -> list[tuple[CrossingTruth, _Crossing]]:
    rows: list[tuple[CrossingTruth, _Crossing]] = []
    seen: set[str] = set()
    for row in truth:
        if row.event_id in seen:
            raise ValueError(f"Repeated event_id in truth: {row.event_id}")
        seen.add(row.event_id)
        if row.enter_ns is None or row.exit_ns is None:
            raise ValueError(f"{row.event_id}: truth needs both enter_ns and exit_ns.")
        if not row.piece_id:
            raise ValueError(f"{row.event_id}: truth needs a piece_id.")
        if row.class_name not in _OUTCOMES:
            raise ValueError(f"{row.event_id}: unknown class_name {row.class_name!r}.")
        x1, x2 = row.lane_extent_px
        if x2 <= x1 or row.exit_ns <= row.enter_ns:
            raise ValueError(f"{row.event_id}: the piece has no size.")
        rows.append((row, _Crossing(x1, x2, row.enter_ns, row.exit_ns)))
    return rows


def _coverage(piece: _Crossing, pulses: Sequence[Pulse], config: SimConfig) -> float:
    """Part of the piece hit by any pulse, worked out nozzle by nozzle."""
    pitch: float = config.nozzle_pitch_px
    nearby: list[Pulse] = [
        p for p in pulses if p.open_ns < piece.exit_ns and p.close_ns > piece.enter_ns
    ]
    covered: float = 0.0
    first: int = max(0, math.floor(piece.x1 / pitch))
    last: int = min(config.nozzle_count - 1, math.ceil(piece.x2 / pitch) - 1)
    for nozzle in range(first, last + 1):
        lane_px: float = min(piece.x2, (nozzle + 1) * pitch) - max(piece.x1, nozzle * pitch)
        open_ns: int = _union_ns(
            [
                (max(p.open_ns, piece.enter_ns), min(p.close_ns, piece.exit_ns))
                for p in nearby
                if p.first_nozzle <= nozzle <= p.last_nozzle
            ]
        )
        covered += lane_px * open_ns
    return covered / ((piece.x2 - piece.x1) * (piece.exit_ns - piece.enter_ns))


def _union_ns(spans: list[tuple[int, int]]) -> int:
    total: int = 0
    reached: int | None = None
    for start, end in sorted(spans):
        if reached is not None:
            start = max(start, reached)
        if end > start:
            total += end - start
            reached = end
    return total
