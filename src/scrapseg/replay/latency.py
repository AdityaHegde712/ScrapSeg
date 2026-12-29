"""Job durations for replay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import blake2b
import json
from pathlib import Path
from typing import Protocol

from scrapseg.contracts import VALID_JOB_KINDS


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


class TraceLatency:
    """Replays recorded job times.

    All job kinds share one position in the recording, because slow moments
    often hit several kinds at once. The position moves on once per window of
    simulated time, so every policy meets the same slow periods. The window
    length is a guess: the recording has no back-to-back runs of one kind.
    """

    def __init__(
        self,
        samples_by_kind: Mapping[str, Sequence[int]],
        seed: int,
        window_ns: int = 50_000_000,
    ) -> None:
        lengths: set[int] = {len(samples) for samples in samples_by_kind.values()}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("Every job kind needs the same number of samples, at least one.")
        if any(sample <= 0 for samples in samples_by_kind.values() for sample in samples):
            raise ValueError("Job durations must be positive.")
        if window_ns <= 0:
            raise ValueError("window_ns must be positive.")
        self._samples: dict[str, tuple[int, ...]] = {
            kind: tuple(samples) for kind, samples in samples_by_kind.items()
        }
        self._round_count: int = lengths.pop()
        self._window_ns: int = window_ns
        # Python's hash() changes between processes, so it cannot be used here.
        digest: bytes = blake2b(str(seed).encode()).digest()
        self._first: int = int.from_bytes(digest[:8], "big") % self._round_count

    @classmethod
    def from_profile(cls, path: Path, seed: int) -> TraceLatency:
        """Load the job times that `scripts/headroom_spike.py` recorded."""
        profile = json.loads(path.read_text(encoding="utf-8"))
        if profile["unit"] != "ns":
            raise ValueError(f"{path.name}: expected times in ns, got {profile['unit']!r}.")
        return cls({kind: profile["samples_ns"][kind] for kind in VALID_JOB_KINDS}, seed)

    def duration_ns(self, job_kind: str, start_ns: int) -> int:
        position: int = (self._first + start_ns // self._window_ns) % self._round_count
        return self._samples[job_kind][position]
