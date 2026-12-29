"""Policy interface and a scripted policy for tests."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Protocol

from scrapseg.contracts import EvidenceRequest, ResourceSnapshot, TrackState


class EvidencePolicy(Protocol):
    def propose(
        self, now_ns: int, tracks: tuple[TrackState, ...], resources: ResourceSnapshot
    ) -> list[EvidenceRequest]: ...


class ScriptedPolicy:
    """Sends each request once, at the first tick at or after its time."""

    def __init__(self, script: Sequence[tuple[int, EvidenceRequest]]) -> None:
        self._waiting: deque[tuple[int, EvidenceRequest]] = deque(
            sorted(script, key=lambda entry: entry[0])
        )

    def propose(
        self, now_ns: int, tracks: tuple[TrackState, ...], resources: ResourceSnapshot
    ) -> list[EvidenceRequest]:
        due: list[EvidenceRequest] = []
        while self._waiting and self._waiting[0][0] <= now_ns:
            due.append(self._waiting.popleft()[1])
        return due
