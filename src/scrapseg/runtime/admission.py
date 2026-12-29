"""Compute Admission gate enforcing worker slack and queue bounds.

Fixes all three PR #6 review findings:
1. Tracks an explicit FIFO queue of outstanding jobs (never forgets queued work on complete()).
2. Removes a job only when complete(request_id, ...) is called (overruns never appear free early).
3. Maintains separate rolling service-time histories per job_kind.
4. Supports optional append-only JSONL event logging for full post-run traceability.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from scrapseg.contracts import Admission, EvidenceRequest, ResourceSnapshot


@dataclass
class OutstandingJob:
    request_id: str
    job_kind: str
    started_at_ns: int | None
    estimated_cost_ns: int


class ComputeAdmissionGate:
    def __init__(
        self,
        queue_capacity: int = 1,
        default_service_ns: int = 15_500_000,
        default_service_ns_by_kind: dict[str, int] | None = None,
        quantile: float = 0.95,
        history_size: int = 128,
        device_name: str = "RTX 5060 Laptop GPU",
        event_log_path: Path | None = None,
    ) -> None:
        if queue_capacity < 0:
            raise ValueError("queue_capacity must be non-negative.")
        if not 0.0 < quantile <= 1.0:
            raise ValueError("quantile must be in (0.0, 1.0].")

        self.queue_capacity: int = queue_capacity
        self.quantile: float = quantile
        self.device_name: str = device_name
        self._default_service_ns: int = default_service_ns
        self._default_service_by_kind: dict[str, int] = dict(default_service_ns_by_kind or {})
        self._history_size: int = history_size
        self._service_histories: dict[str, deque[int]] = defaultdict(
            lambda: deque(maxlen=self._history_size)
        )
        self._outstanding: deque[OutstandingJob] = deque()
        self._event_log_path: Path | None = event_log_path

        if self._event_log_path is not None:
            self._event_log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log_event(self, event_type: str, payload: dict[str, object]) -> None:
        if self._event_log_path is None:
            return

        record: dict[str, object] = {"event": event_type, **payload}
        with self._event_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def _percentile_ns(self, job_kind: str, pct: float) -> int:
        history: deque[int] | None = self._service_histories.get(job_kind)
        if not history:
            return self._default_service_by_kind.get(job_kind, self._default_service_ns)

        ordered: list[int] = sorted(history)
        idx: int = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
        return ordered[idx]

    def _compute_worker_free_ns(self, now_ns: int) -> int:
        if not self._outstanding:
            return now_ns

        head: OutstandingJob = self._outstanding[0]
        head_start_ns: int = head.started_at_ns if head.started_at_ns is not None else now_ns
        cursor_ns: int = max(now_ns, head_start_ns + head.estimated_cost_ns)
        for job in list(self._outstanding)[1:]:
            cursor_ns += job.estimated_cost_ns
        return cursor_ns

    def _pending_count(self) -> int:
        # First job in _outstanding is running; remaining jobs are queued.
        return max(0, len(self._outstanding) - 1)

    def snapshot(self, now_ns: int, job_kind: str = "frame_640") -> ResourceSnapshot:
        quantiles_by_kind: dict[str, dict[str, int]] = {}
        known_kinds: set[str] = (
            set(self._default_service_by_kind.keys())
            | set(self._service_histories.keys())
            | {job_kind}
        )
        for kind in sorted(known_kinds):
            quantiles_by_kind[kind] = {
                "p50_ns": self._percentile_ns(kind, 0.50),
                "p95_ns": self._percentile_ns(kind, 0.95),
                "p99_ns": self._percentile_ns(kind, 0.99),
            }

        return ResourceSnapshot(
            time_ns=now_ns,
            worker_free_ns=self._compute_worker_free_ns(now_ns),
            pending_jobs=self._pending_count(),
            service_p50_ns=self._percentile_ns(job_kind, 0.50),
            service_p95_ns=self._percentile_ns(job_kind, 0.95),
            service_p99_ns=self._percentile_ns(job_kind, 0.99),
            queue_capacity=self.queue_capacity,
            device_name=self.device_name,
            reservations_ns=max(0, self._compute_worker_free_ns(now_ns) - now_ns),
            service_quantiles_by_kind=quantiles_by_kind,
        )

    def evaluate(self, request: EvidenceRequest, now_ns: int) -> Admission:
        snap: ResourceSnapshot = self.snapshot(now_ns, job_kind=request.job_kind)
        if now_ns >= request.latest_ready_ns:
            admission = Admission(
                request_id=request.request_id,
                accepted=False,
                reason="past_deadline",
                predicted_ready_ns=now_ns,
                decision_ns=now_ns,
                slack_ns=request.latest_ready_ns - now_ns,
                job_kind=request.job_kind,
            )
            self._log_event("evaluate", asdict(admission))
            return admission

        estimated_service_ns: int = max(
            request.estimated_cost_ns,
            self._percentile_ns(request.job_kind, self.quantile),
        )
        predicted_ready_ns: int = max(now_ns, snap.worker_free_ns) + estimated_service_ns
        slack_ns: int = request.latest_ready_ns - predicted_ready_ns

        has_running_job: bool = len(self._outstanding) > 0
        if has_running_job and self._pending_count() >= self.queue_capacity:
            admission = Admission(
                request_id=request.request_id,
                accepted=False,
                reason="queue_full",
                predicted_ready_ns=predicted_ready_ns,
                decision_ns=now_ns,
                slack_ns=slack_ns,
                job_kind=request.job_kind,
            )
            self._log_event("evaluate", asdict(admission))
            return admission

        if slack_ns < 0:
            admission = Admission(
                request_id=request.request_id,
                accepted=False,
                reason="insufficient_slack",
                predicted_ready_ns=predicted_ready_ns,
                decision_ns=now_ns,
                slack_ns=slack_ns,
                job_kind=request.job_kind,
            )
            self._log_event("evaluate", asdict(admission))
            return admission

        admission = Admission(
            request_id=request.request_id,
            accepted=True,
            reason="accepted",
            predicted_ready_ns=predicted_ready_ns,
            decision_ns=now_ns,
            slack_ns=slack_ns,
            job_kind=request.job_kind,
        )
        self._log_event("evaluate", asdict(admission))
        return admission

    def reserve(self, admission: Admission, now_ns: int) -> None:
        if not admission.accepted:
            raise ValueError(f"Cannot reserve rejected request: {admission.request_id}")

        start_ns: int = self._compute_worker_free_ns(admission.decision_ns)
        est_cost_ns: int = max(0, admission.predicted_ready_ns - start_ns)
        job: OutstandingJob = OutstandingJob(
            request_id=admission.request_id,
            job_kind=admission.job_kind,
            started_at_ns=now_ns if not self._outstanding else None,
            estimated_cost_ns=est_cost_ns,
        )
        self._outstanding.append(job)
        self._log_event(
            "reserve",
            {
                "request_id": job.request_id,
                "job_kind": job.job_kind,
                "now_ns": now_ns,
                "estimated_cost_ns": job.estimated_cost_ns,
                "outstanding_count": len(self._outstanding),
            },
        )

    def complete(
        self,
        request_id: str,
        actual_cost_ns: int,
        finished_ns: int,
        job_kind: str | None = None,
    ) -> None:
        if actual_cost_ns < 0:
            raise ValueError("actual_cost_ns must be non-negative.")

        removed: OutstandingJob | None = None
        for idx, job in enumerate(self._outstanding):
            if job.request_id == request_id:
                removed = job
                del self._outstanding[idx]
                break

        if removed is None:
            raise KeyError(f"Unknown outstanding request_id: {request_id}")

        if self._outstanding and self._outstanding[0].started_at_ns is None:
            self._outstanding[0].started_at_ns = finished_ns

        resolved_kind: str = job_kind if job_kind is not None else removed.job_kind
        self._service_histories[resolved_kind].append(actual_cost_ns)
        self._log_event(
            "complete",
            {
                "request_id": request_id,
                "job_kind": resolved_kind,
                "actual_cost_ns": actual_cost_ns,
                "finished_ns": finished_ns,
                "outstanding_count": len(self._outstanding),
            },
        )
