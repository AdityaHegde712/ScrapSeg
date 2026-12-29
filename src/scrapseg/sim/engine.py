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
    SortTarget,
    TrackState,
)
from scrapseg.policy.base import EvidencePolicy
from scrapseg.replay.latency import LatencyModel
from scrapseg.replay.tiles import resolve_tiles
from scrapseg.replay.workload import Workload
from scrapseg.runtime import ComputeAdmissionGate
from scrapseg.sim.config import SimConfig
from scrapseg.sim.ejector import (
    Ejector,
    Pulse,
    commit_deadline_ns,
    make_target,
    plan_pulse,
    should_eject,
)
from scrapseg.sim.events import Event, EventKind, EventLog, EventQueue
from scrapseg.sim.tracker import BeltTracker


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
    pulses: tuple[Pulse, ...]


@dataclass(frozen=True)
class _RunningJob:
    request: EvidenceRequest
    frame: Frame
    duration_ns: int


@dataclass(frozen=True)
class _PlannedCommit:
    time_ns: int
    late: bool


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
        self._tracker: BeltTracker = BeltTracker(config)
        self._ejector: Ejector = Ejector(config.nozzle_cooldown_ns)
        self._evidence: list[EvidenceResult] = []
        self._request_ids: set[str] = set()
        self._running: _RunningJob | None = None
        self._waiting: deque[EvidenceRequest] = deque()
        self._planned: dict[int, _PlannedCommit] = {}  # by track ID, until committed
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
        return SimResult(
            log=self._log, evidence=tuple(self._evidence), pulses=self._ejector.pulses
        )

    def _handle(self, event: Event) -> None:
        if event.kind is EventKind.JOB_FINISHED:
            self._finish_job(event.time_ns)
            self._schedule_tick(event.time_ns)
        elif event.kind is EventKind.FRAME_ARRIVED:
            self._schedule_tick(event.time_ns)
        elif event.kind is EventKind.POLICY_TICK:
            self._ask_policy(event.time_ns)
        elif event.kind is EventKind.COMMIT:
            self._commit(event)
        elif event.kind is EventKind.PULSE_OPENED:
            self._log_pulse(event.payload)

    def _schedule_tick(self, now_ns: int) -> None:
        if self._last_tick_ns != now_ns:
            self._last_tick_ns = now_ns
            self._queue.push(now_ns, EventKind.POLICY_TICK)

    def _ask_policy(self, now_ns: int) -> None:
        requests: list[EvidenceRequest] = self._policy.propose(
            now_ns, self._tracker.active(), self._gate.snapshot(now_ns)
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
        if self._workload.has_ended(request.stream_id, now_ns):
            self._log_admission(request, now_ns, accepted=False, reason="run_ended")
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
        self._update_tracks(job, observations, now_ns)
        if self._waiting:
            self._start_job(self._waiting.popleft(), now_ns)

    def _update_tracks(
        self, job: _RunningJob, observations: tuple[InstanceObservation, ...], now_ns: int
    ) -> None:
        # A piece that passed the nozzles before this frame was captured cannot be in it.
        self._tracker.drop_passed(job.frame.capture_time_ns)
        changed: tuple[int, ...] = self._tracker.update(
            job.request.stream_id, job.frame.capture_time_ns, observations
        )
        for track_id in changed:
            if self._tracker.is_committed(track_id):
                continue
            deadline_ns: int = commit_deadline_ns(self._tracker.get(track_id), self._config)
            # A track that already had a plan was known in time, so a small box
            # change now cannot make it late.
            late: bool = now_ns > deadline_ns and track_id not in self._planned
            commit_ns: int = max(now_ns, deadline_ns)
            self._planned[track_id] = _PlannedCommit(commit_ns, late)
            self._queue.push(commit_ns, EventKind.COMMIT, track_id)

    def _commit(self, event: Event) -> None:
        """Decide every track due now, then send the commands together."""
        now_ns: int = event.time_ns
        due: list[int] = [event.payload]
        while (following := self._queue.peek()) is not None and (
            following.time_ns == now_ns and following.kind is EventKind.COMMIT
        ):
            due.append(self._queue.pop().payload)

        commands: list[tuple[SortTarget, Pulse]] = []
        for track_id in due:
            planned: _PlannedCommit | None = self._planned.get(track_id)
            if planned is None or planned.time_ns != now_ns:
                continue  # already committed, or a later look replaced this plan
            del self._planned[track_id]
            track: TrackState = self._tracker.get(track_id)
            self._tracker.mark_committed(track_id)
            eject: bool = should_eject(track)
            self._log.append(
                "commit",
                now_ns,
                stream_id=track.stream_id,
                track_id=track_id,
                decision="eject" if eject else "pass",
                late=planned.late,
            )
            if eject:
                commands.append(self._command(track, now_ns, planned.late))

        by_id: dict[str, tuple[SortTarget, Pulse]] = {c[0].command_id: c for c in commands}
        for result in self._ejector.dispatch(commands, now_ns):
            target, pulse = by_id[result.command_id]
            if result.success:
                self._queue.push(pulse.open_ns, EventKind.PULSE_OPENED, pulse)
            else:
                self._log.append(
                    "command_rejected",
                    now_ns,
                    command_id=target.command_id,
                    stream_id=target.stream_id,
                    track_id=target.track_id,
                    reason=result.failure_reason,
                    blocked_by=self._ejector.blocked_by.get(target.command_id),
                )

    def _command(self, track: TrackState, now_ns: int, late: bool) -> tuple[SortTarget, Pulse]:
        target: SortTarget = make_target(track, now_ns, self._config)
        pulse: Pulse = plan_pulse(track, self._config)
        if not late and target.deadline_ns < now_ns:
            # The last look moved the deadline just into the past: open as soon as possible.
            target = replace(target, deadline_ns=now_ns)
            pulse = replace(pulse, open_ns=now_ns + self._config.actuation_lead_ns)
        return target, pulse

    def _log_pulse(self, pulse: Pulse) -> None:
        self._log.append(
            "pulse",
            pulse.open_ns,
            command_id=pulse.command_id,
            stream_id=pulse.stream_id,
            first_nozzle=pulse.first_nozzle,
            last_nozzle=pulse.last_nozzle,
            close_ns=pulse.close_ns,
        )
