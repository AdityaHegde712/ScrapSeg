"""Job durations for replay."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class LatencyModel(Protocol):
    def duration_ns(self, job_kind: str, start_ns: int) -> int: ...


class FixedLatency:
    """The same duration every time, per job kind."""

    def __init__(self, by_kind: Mapping[str, int]) -> None:
        if any(duration <= 0 for duration in by_kind.values()):
            raise ValueError("Job durations must be positive.")
        self._by_kind: dict[str, int] = dict(by_kind)

    def duration_ns(self, job_kind: str, start_ns: int) -> int:
        return self._by_kind[job_kind]
