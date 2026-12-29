"""Event queue and event log."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import heapq
import json
from typing import Any


class EventKind(IntEnum):
    """The value is the order in which events at the same time are handled."""

    JOB_FINISHED = 0
    FRAME_ARRIVED = 1
    POLICY_TICK = 2
    COMMIT = 3
    PULSE_OPENED = 4


@dataclass(frozen=True)
class Event:
    time_ns: int
    kind: EventKind
    seq: int
    payload: Any


class EventQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, int, Event]] = []
        self._next_seq: int = 0
        self._now_ns: int | None = None

    def push(self, time_ns: int, kind: EventKind, payload: Any = None) -> None:
        if self._now_ns is not None and time_ns < self._now_ns:
            raise ValueError(f"Cannot add an event in the past: {time_ns} < {self._now_ns}")
        event: Event = Event(time_ns, kind, self._next_seq, payload)
        self._next_seq += 1
        # seq is unique, so the comparison never reaches the event itself.
        heapq.heappush(self._heap, (time_ns, int(kind), event.seq, event))

    def pop(self) -> Event:
        event: Event = heapq.heappop(self._heap)[3]
        self._now_ns = event.time_ns
        return event

    def peek(self) -> Event | None:
        return self._heap[0][3] if self._heap else None

    def __len__(self) -> int:
        return len(self._heap)


class EventLog:
    def __init__(self) -> None:
        self._records: list[dict[str, object]] = []

    def append(self, event: str, time_ns: int, **fields: object) -> None:
        self._records.append({"event": event, "time_ns": time_ns, **fields})

    def records(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(record) for record in self._records)

    def to_bytes(self) -> bytes:
        """One JSON object per line, with sorted keys and no spaces."""
        return b"".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
            for record in self._records
        )
