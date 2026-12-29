"""Belts, runs and frame arrival times."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from scrapseg.contracts import Frame
from scrapseg.sim.config import SimConfig


@dataclass(frozen=True)
class BeltRun:
    stream_id: str
    run_id: str
    start_ns: int
    frame_count: int


class Workload:
    def __init__(self, belts: Sequence[BeltRun], config: SimConfig) -> None:
        self.belts: tuple[BeltRun, ...] = tuple(belts)
        self._config: SimConfig = config
        self._by_stream: dict[str, BeltRun] = {belt.stream_id: belt for belt in self.belts}
        if len(self._by_stream) != len(self.belts):
            raise ValueError("Each belt needs its own stream_id.")

    def belt(self, stream_id: str) -> BeltRun:
        if stream_id not in self._by_stream:
            raise ValueError(f"Unknown stream_id: {stream_id}")
        return self._by_stream[stream_id]

    def frames(self) -> Iterator[Frame]:
        for belt in self.belts:
            for frame_id in range(belt.frame_count):
                yield self._frame(belt, frame_id)

    def latest_frame(self, stream_id: str, now_ns: int) -> Frame | None:
        """Newest frame captured by now; the last frame once the run has ended."""
        belt: BeltRun = self.belt(stream_id)
        newest: int = (now_ns - belt.start_ns) // self._config.frame_interval_ns
        frame_id: int = min(newest, belt.frame_count - 1)
        return self._frame(belt, frame_id) if frame_id >= 0 else None

    def has_ended(self, stream_id: str, now_ns: int) -> bool:
        """True once the frame after the last one would have arrived."""
        belt: BeltRun = self.belt(stream_id)
        return now_ns >= belt.start_ns + belt.frame_count * self._config.frame_interval_ns

    def _frame(self, belt: BeltRun, frame_id: int) -> Frame:
        return Frame(
            stream_id=belt.stream_id,
            frame_id=frame_id,
            capture_time_ns=belt.start_ns + frame_id * self._config.frame_interval_ns,
            image_ref=f"{belt.run_id}/{frame_id}",
            width=self._config.frame_width,
            height=self._config.frame_height,
        )
