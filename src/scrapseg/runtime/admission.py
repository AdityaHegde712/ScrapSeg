"""Compute Admission gate enforcing worker slack and queue bounds.

Implements the RFC 003 / PLAN.md hard boundary: the Evidence Policy proposes
requests, and ComputeAdmissionGate decides whether the worker can finish them
before latest_ready_ns using profiled service-time quantiles.
"""

from __future__ import annotations

from collections import deque
import math

from scrapseg.contracts import Admission, EvidenceRequest, ResourceSnapshot


class ComputeAdmissionGate:
    def __init__(
        self,
        queue_capacity: int = 1,
        default_service_ns: int = 15_500_000,
        quantile: float = 0.95,
        history_size: int = 128,
        device_name: str = "RTX 5060 Laptop GPU",
    ) -> None:
        if queue_capacity < 0:
            raise ValueError("queue_capacity must be non-negative.")
        if not 0.0 < quantile <= 1.0:
            raise ValueError("quantile must be in (0.0, 1.0].")

        self.queue_capacity: int = queue_capacity
        self.quantile: float = quantile
        self.device_name: str = device_name
        self._default_service_ns: int = default_service_ns
        self._service_history_ns: deque[int] = deque(maxlen=history_size)
        self._worker_free_ns: int = 0
        self._pending_jobs: int = 0

    def _percentile_ns(self, pct: float) -> int:
        if not self._service_history_ns:
            return self._default_service_ns

        ordered: list[int] = sorted(self._service_history_ns)
        idx: int = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
        return ordered[idx]

    def snapshot(self, now_ns: int) -> ResourceSnapshot:
        return ResourceSnapshot(
            time_ns=now_ns,
            worker_free_ns=max(now_ns, self._worker_free_ns),
            pending_jobs=self._pending_jobs,
            service_p50_ns=self._percentile_ns(0.50),
            service_p95_ns=self._percentile_ns(0.95),
            service_p99_ns=self._percentile_ns(0.99),
            queue_capacity=self.queue_capacity,
            device_name=self.device_name,
        )

    def evaluate(self, request: EvidenceRequest, now_ns: int) -> Admission:
        snap: ResourceSnapshot = self.snapshot(now_ns)
        if now_ns >= request.latest_ready_ns:
            return Admission(
                request_id=request.request_id,
                accepted=False,
                reason="past_deadline",
                predicted_ready_ns=now_ns,
                decision_ns=now_ns,
                slack_ns=request.latest_ready_ns - now_ns,
            )

        estimated_service_ns: int = max(
            request.estimated_cost_ns,
            self._percentile_ns(self.quantile),
        )
        predicted_ready_ns: int = max(now_ns, snap.worker_free_ns) + estimated_service_ns
        slack_ns: int = request.latest_ready_ns - predicted_ready_ns

        if self._pending_jobs >= self.queue_capacity and snap.worker_free_ns > now_ns:
            return Admission(
                request_id=request.request_id,
                accepted=False,
                reason="queue_full",
                predicted_ready_ns=predicted_ready_ns,
                decision_ns=now_ns,
                slack_ns=slack_ns,
            )

        if slack_ns < 0:
            return Admission(
                request_id=request.request_id,
                accepted=False,
                reason="insufficient_slack",
                predicted_ready_ns=predicted_ready_ns,
                decision_ns=now_ns,
                slack_ns=slack_ns,
            )

        return Admission(
            request_id=request.request_id,
            accepted=True,
            reason="accepted",
            predicted_ready_ns=predicted_ready_ns,
            decision_ns=now_ns,
            slack_ns=slack_ns,
        )

    def reserve(self, admission: Admission, now_ns: int) -> None:
        if not admission.accepted:
            raise ValueError(f"Cannot reserve rejected request: {admission.request_id}")

        if self._worker_free_ns > now_ns:
            self._pending_jobs += 1
        self._worker_free_ns = max(self._worker_free_ns, admission.predicted_ready_ns)

    def complete(self, actual_cost_ns: int, finished_ns: int) -> None:
        if actual_cost_ns < 0:
            raise ValueError("actual_cost_ns must be non-negative.")

        self._service_history_ns.append(actual_cost_ns)
        if self._pending_jobs > 0:
            self._pending_jobs -= 1
        self._worker_free_ns = max(finished_ns, 0)
