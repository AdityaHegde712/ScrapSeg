"""Event loop and GPU worker.

Nothing here may see truth, or anything about a job before it would really be
known: a job's duration and predictions stay hidden until the job finishes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Protocol

from scrapseg.contracts import (
    Admission,
    EvidenceRequest,
    EvidenceResult,
    Frame,
    InstanceObservation,
)
from scrapseg.policy.base import EvidencePolicy
from scrapseg.replay.latency import LatencyModel
from scrapseg.replay.tiles import resolve_tiles
from scrapseg.replay.workload import Workload
from scrapseg.runtime import ComputeAdmissionGate
from scrapseg.sim.config import SimConfig
from scrapseg.sim.events import Event, EventKind, EventLog, EventQueue


class PredictionBackend(Protocol):
    def predict(
        self,
        run_id: str,
        frame: Frame,
        job_kind: str,
        roi_xyxy_px: tuple[int, int, int, int] | None,
    ) -> tuple[InstanceObservation, ...]: ...


@dataclass(frozen=True)
class SimResult:
    log: EventLog
    evidence: tuple[EvidenceResult, ...]


@dataclass(frozen=True)
class _RunningJob:
    request: EvidenceRequest
    frame: Frame
    duration_ns: int


class Simulator:
    def __init__(
        self,
        workload: Workload,
        policy: EvidencePolicy,
        gate: ComputeAdmissionGate,
        backend: PredictionBackend,
        latency: LatencyModel,
        config: SimConfig,
        max_events: int = 5_000_000,
    ) -> None:
        self._workload: Workload = workload
        self._policy: EvidencePolicy = policy
        self._gate: ComputeAdmissionGate = gate
        self._backend: PredictionBackend = backend
        self._latency: LatencyModel = latency
        self._config: SimConfig = config
        self._max_events: int = max_events

        self._queue: EventQueue = EventQueue()
        self._log: EventLog = EventLog()
        self._evidence: list[EvidenceResult] = []
        self._request_ids: set[str] = set()
        self._running: _RunningJob | None = None
        self._waiting: deque[EvidenceRequest] = deque()
        self._last_tick_ns: int | None = None
        self._started: bool = False

    def run(self) -> SimResult:
        if self._started:
            raise RuntimeError("A Simulator can run only once; the gate keeps its history.")
        self._started = True

        for frame in self._workload.frames():
            self._queue.push(frame.capture_time_ns, EventKind.FRAME_ARRIVED, frame)
        handled: int = 0
        while self._queue:
            handled += 1
            if handled > self._max_events:
                raise RuntimeError(f"Stopped after max_events={self._max_events} events.")
            self._handle(self._queue.pop())
        return SimResult(log=self._log, evidence=tuple(self._evidence))

    def _handle(self, event: Event) -> None:
        if event.kind is EventKind.JOB_FINISHED:
            self._finish_job(event.time_ns)
            self._schedule_tick(event.time_ns)
        elif event.kind is EventKind.FRAME_ARRIVED:
            self._schedule_tick(event.time_ns)
        elif event.kind is EventKind.POLICY_TICK:
            self._ask_policy(event.time_ns)

    def _schedule_tick(self, now_ns: int) -> None:
        if self._last_tick_ns != now_ns:
            self._last_tick_ns = now_ns
            self._queue.push(now_ns, EventKind.POLICY_TICK)

    def _ask_policy(self, now_ns: int) -> None:
        requests: list[EvidenceRequest] = self._policy.propose(
            now_ns, (), self._gate.snapshot(now_ns)
        )
        for request in requests:
            self._admit(request, now_ns)

    def _admit(self, request: EvidenceRequest, now_ns: int) -> None:
        if request.request_id in self._request_ids:
            raise ValueError(f"Reused request_id: {request.request_id}")
        self._request_ids.add(request.request_id)
        resolve_tiles(request.job_kind, request.roi_xyxy_px, self._config)  # raises if invalid

        if self._workload.latest_frame(request.stream_id, now_ns) is None:
            self._log_admission(request, now_ns, accepted=False, reason="no_frame")
            return
        admission: Admission = self._gate.evaluate(request, now_ns)
        self._log_admission(
            request,
            now_ns,
            accepted=admission.accepted,
            reason=admission.reason,
            predicted_ready_ns=admission.predicted_ready_ns,
        )
        if not admission.accepted:
            return
        self._gate.reserve(admission, now_ns)
        if self._running is None:
            self._start_job(request, now_ns)
        else:
            self._waiting.append(request)

    def _log_admission(
        self,
        request: EvidenceRequest,
        now_ns: int,
        accepted: bool,
        reason: str,
        predicted_ready_ns: int | None = None,
    ) -> None:
        self._log.append(
            "admission",
            now_ns,
            request_id=request.request_id,
            stream_id=request.stream_id,
            job_kind=request.job_kind,
            accepted=accepted,
            reason=reason,
            predicted_ready_ns=predicted_ready_ns,
        )

    def _start_job(self, request: EvidenceRequest, now_ns: int) -> None:
        frame: Frame | None = self._workload.latest_frame(request.stream_id, now_ns)
        if frame is None:
            raise RuntimeError(f"No frame for accepted request {request.request_id}")
        duration_ns: int = self._latency.duration_ns(request.job_kind, now_ns)
        if duration_ns <= 0:
            raise ValueError(f"Job durations must be positive, got {duration_ns}.")
        self._running = _RunningJob(request, frame, duration_ns)
        self._queue.push(now_ns + duration_ns, EventKind.JOB_FINISHED)
        # The duration is not known yet, so it is logged only when the job finishes.
        self._log.append(
            "job_start",
            now_ns,
            request_id=request.request_id,
            stream_id=request.stream_id,
            job_kind=request.job_kind,
            frame_id=frame.frame_id,
        )

    def _finish_job(self, now_ns: int) -> None:
        job: _RunningJob | None = self._running
        if job is None:
            raise RuntimeError("A job finished, but none was running.")
        self._running = None
        request: EvidenceRequest = job.request
        self._gate.complete(request.request_id, job.duration_ns, now_ns, request.job_kind)

        run_id: str = self._workload.belt(request.stream_id).run_id
        observations: tuple[InstanceObservation, ...] = tuple(
            replace(obs, stream_id=request.stream_id, inference_end_ns=now_ns)
            for obs in self._backend.predict(
                run_id, job.frame, request.job_kind, request.roi_xyxy_px
            )
        )
        self._evidence.append(
            EvidenceResult(
                request_id=request.request_id,
                source="simulator",
                observed_ns=job.frame.capture_time_ns,
                available_ns=now_ns,
                outcome="completed",
                actual_cost_ns=job.duration_ns,
                observations=observations,
            )
        )
        self._log.append(
            "job_finish",
            now_ns,
            request_id=request.request_id,
            stream_id=request.stream_id,
            job_kind=request.job_kind,
            frame_id=job.frame.frame_id,
            duration_ns=job.duration_ns,
            observation_count=len(observations),
        )
        if self._waiting:
            self._start_job(self._waiting.popleft(), now_ns)
