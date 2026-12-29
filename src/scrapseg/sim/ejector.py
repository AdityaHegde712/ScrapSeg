"""Commit rule and air pulses.

Track boxes are `(x1, y1, x2, y2)` in belt coordinates, so `y2` is the front
edge (first to reach the nozzles) and `y1` is the back edge.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from scrapseg.contracts import SortResult, SortTarget, TrackState
from scrapseg.sim.config import SimConfig

POLICY_VERSION: str = "commit-v1"
_MIN_COPPER_SCORE: float = 0.5


@dataclass(frozen=True)
class Pulse:
    command_id: str
    stream_id: str
    first_nozzle: int
    last_nozzle: int  # inclusive
    open_ns: int
    close_ns: int


def should_eject(track: TrackState) -> bool:
    copper: float = track.class_evidence.get("copper", 0.0)
    return copper >= _MIN_COPPER_SCORE and copper > track.class_evidence.get("steel", 0.0)


def plan_pulse(track: TrackState, config: SimConfig) -> Pulse:
    x1, y1, x2, y2 = track.bbox_xyxy_px
    last: int = config.nozzle_count - 1
    return Pulse(
        command_id=_command_id(track),
        stream_id=track.stream_id,
        first_nozzle=min(max(math.floor(x1 / config.nozzle_pitch_px), 0), last),
        last_nozzle=min(max(math.ceil(x2 / config.nozzle_pitch_px) - 1, 0), last),
        open_ns=config.nozzle_time_ns(y2) - config.pulse_pad_ns,
        close_ns=config.nozzle_time_ns(y1) + config.pulse_pad_ns,
    )


def commit_deadline_ns(track: TrackState, config: SimConfig) -> int:
    """The last moment a command can still open the valves in time."""
    return plan_pulse(track, config).open_ns - config.actuation_lead_ns


def make_target(track: TrackState, now_ns: int, config: SimConfig) -> SortTarget:
    return SortTarget(
        stream_id=track.stream_id,
        command_id=_command_id(track),
        track_id=track.track_id,
        destination="copper",
        coordinate_frame=track.coordinate_frame,
        target_position=track.position,
        earliest_time_ns=now_ns,
        deadline_ns=commit_deadline_ns(track, config),
        confidence=track.class_evidence.get("copper", 0.0),
        policy_version=POLICY_VERSION,
    )


class Ejector:
    """Sends commands earliest deadline first.

    A command reserves its nozzles for the whole pulse plus a cooldown. A command
    that is late, or that needs a reserved nozzle, is rejected whole.
    """

    def __init__(self, cooldown_ns: int) -> None:
        if cooldown_ns < 0:
            raise ValueError("cooldown_ns cannot be negative.")
        self._cooldown_ns: int = cooldown_ns
        self._pulses: list[Pulse] = []
        self._reserved: list[Pulse] = []  # pulses that can still block a new one
        self._blocked_by: dict[str, str] = {}

    @property
    def pulses(self) -> tuple[Pulse, ...]:
        return tuple(self._pulses)

    @property
    def blocked_by(self) -> dict[str, str]:
        """For each command rejected as a conflict, the command that held a nozzle."""
        return dict(self._blocked_by)

    def dispatch(
        self, commands: Sequence[tuple[SortTarget, Pulse]], now_ns: int
    ) -> tuple[SortResult, ...]:
        self._reserved = [p for p in self._reserved if p.close_ns + self._cooldown_ns > now_ns]
        results: list[SortResult] = []
        for target, pulse in sorted(commands, key=lambda c: (c[0].deadline_ns, c[0].command_id)):
            if now_ns > target.deadline_ns:
                results.append(SortResult(target.command_id, now_ns, False, "late"))
                continue
            holder: Pulse | None = next(
                (held for held in self._reserved if self._conflict(held, pulse)), None
            )
            if holder is not None:
                self._blocked_by[target.command_id] = holder.command_id
                results.append(SortResult(target.command_id, now_ns, False, "conflict"))
                continue
            self._reserved.append(pulse)
            self._pulses.append(pulse)
            results.append(SortResult(target.command_id, pulse.close_ns, True))
        return tuple(results)

    def _conflict(self, a: Pulse, b: Pulse) -> bool:
        return (
            a.stream_id == b.stream_id
            and a.first_nozzle <= b.last_nozzle
            and b.first_nozzle <= a.last_nozzle
            and a.open_ns < b.close_ns + self._cooldown_ns
            and b.open_ns < a.close_ns + self._cooldown_ns
        )


def _command_id(track: TrackState) -> str:
    return f"{track.stream_id}:{track.track_id}"
