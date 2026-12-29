"""Job durations for replay.

There are two ways to replay a recording:

- `TraceLatency` follows simulated time, so every policy meets the same slow
  periods. Use it to compare policies. It repeats and skips samples.
- `OrderedTraceLatency` gives each job the next sample, so the recorded order is
  kept exactly. Which job gets which sample then depends on the policy.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from hashlib import blake2b
import json
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from scrapseg.contracts import VALID_JOB_KINDS

if TYPE_CHECKING:
    from typing import Self


class LatencyModel(Protocol):
    """The simulator asks exactly once per job, when the job starts."""

    def duration_ns(self, job_kind: str, start_ns: int) -> int: ...


class FixedLatency:
    """The same duration every time, per job kind."""

    def __init__(self, by_kind: Mapping[str, int]) -> None:
        if any(duration <= 0 for duration in by_kind.values()):
            raise ValueError("Job durations must be positive.")
        self._by_kind: dict[str, int] = dict(by_kind)

    def duration_ns(self, job_kind: str, start_ns: int) -> int:
        return self._by_kind[job_kind]


class _Recording:
    """Recorded job times: one sample per job kind in every round."""

    def __init__(self, samples_by_kind: Mapping[str, Sequence[int]], seed: int) -> None:
        lengths: set[int] = {len(samples) for samples in samples_by_kind.values()}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("Every job kind needs the same number of samples, at least one.")
        if any(sample <= 0 for samples in samples_by_kind.values() for sample in samples):
            raise ValueError("Job durations must be positive.")
        self._samples: dict[str, tuple[int, ...]] = {
            kind: tuple(samples) for kind, samples in samples_by_kind.items()
        }
        self._round_count: int = lengths.pop()
        # Python's hash() changes between processes, so it cannot be used here.
        digest: bytes = blake2b(str(seed).encode()).digest()
        self._first: int = int.from_bytes(digest[:8], "big") % self._round_count

    @classmethod
    def from_profile(cls, path: Path, seed: int) -> Self:
        """Load the job times that `scripts/headroom_spike.py` recorded."""
        profile = json.loads(path.read_text(encoding="utf-8"))
        if profile["unit"] != "ns":
            raise ValueError(f"{path.name}: expected times in ns, got {profile['unit']!r}.")
        return cls({kind: profile["samples_ns"][kind] for kind in VALID_JOB_KINDS}, seed)

    def _sample(self, job_kind: str, steps: int) -> int:
        """The sample this many rounds after the first; the recording wraps around."""
        return self._samples[job_kind][(self._first + steps) % self._round_count]


class TraceLatency(_Recording):
    """Replays recorded job times by simulated time.

    All job kinds share one position in the recording, because slow moments
    often hit several kinds at once. The position moves on once per window of
    simulated time, so every policy meets the same slow periods. Jobs that start
    in the same window repeat a sample, and windows without a job skip theirs.
    The window length is a guess: the recording has no back-to-back runs of one kind.
    """

    def __init__(
        self,
        samples_by_kind: Mapping[str, Sequence[int]],
        seed: int,
        window_ns: int = 50_000_000,
    ) -> None:
        super().__init__(samples_by_kind, seed)
        if window_ns <= 0:
            raise ValueError("window_ns must be positive.")
        self._window_ns: int = window_ns

    def duration_ns(self, job_kind: str, start_ns: int) -> int:
        return self._sample(job_kind, start_ns // self._window_ns)


class OrderedTraceLatency(_Recording):
    """Replays recorded job times one by one, ignoring simulated time.

    Each job kind has its own place in the recording, so no sample is repeated
    or skipped until the recording wraps around. The model remembers its place:
    make a new one for every run.
    """

    def __init__(self, samples_by_kind: Mapping[str, Sequence[int]], seed: int) -> None:
        super().__init__(samples_by_kind, seed)
        self._used: Counter[str] = Counter()

    def duration_ns(self, job_kind: str, start_ns: int) -> int:
        duration_ns: int = self._sample(job_kind, self._used[job_kind])
        self._used[job_kind] += 1
        return duration_ns
