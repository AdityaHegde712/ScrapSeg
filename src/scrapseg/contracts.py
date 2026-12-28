"""Core data contracts for ScrapSeg Track A and Track B integration.

All timestamps use integer nanoseconds within a documented clock domain.
Coordinate frames and units are explicit so image-space and physical-space
states never get mixed silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


VALID_JOB_KINDS: tuple[str, ...] = ("frame_640", "tile_1", "tile_row", "tiles_all")


@dataclass(frozen=True)
class Frame:
    stream_id: str
    frame_id: int
    capture_time_ns: int
    image_ref: str
    width: int
    height: int
    calibration_id: str | None = None


@dataclass(frozen=True)
class InstanceObservation:
    stream_id: str
    frame_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy_px: tuple[float, float, float, float]
    mask_polygon_px: tuple[tuple[float, float], ...] = ()
    class_scores: dict[str, float] = field(default_factory=dict)
    inference_end_ns: int = 0
    source_tile: str | None = None


@dataclass
class TrackState:
    stream_id: str
    track_id: int
    last_seen_ns: int
    class_evidence: dict[str, float]
    bbox_xyxy_px: tuple[float, float, float, float]
    coordinate_frame: str
    position: tuple[float, float]
    velocity: tuple[float, float]
    uncertainty: float
    status: str = "active"
    mask_polygon_px: tuple[tuple[float, float], ...] = ()
    age_frames: int = 1


@dataclass(frozen=True)
class SortTarget:
    stream_id: str
    command_id: str
    track_id: int
    destination: str
    coordinate_frame: str
    target_position: tuple[float, float]
    earliest_time_ns: int
    deadline_ns: int
    confidence: float
    policy_version: str


@dataclass(frozen=True)
class SortResult:
    command_id: str
    completion_time_ns: int
    success: bool
    failure_reason: str | None = None
    verified_destination: str | None = None


@dataclass(frozen=True)
class ResourceSnapshot:
    time_ns: int
    worker_free_ns: int
    pending_jobs: int
    service_p50_ns: int
    service_p95_ns: int
    service_p99_ns: int
    queue_capacity: int
    device_name: str = "unknown"
    reservations_ns: int = 0
    service_quantiles_by_kind: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class EvidenceRequest:
    stream_id: str
    request_id: str
    scope: str  # "frame" | "tile" | "track"
    track_ids: tuple[int, ...]
    kind: str  # "refresh_frame" | "recheck_tile" | "discovery"
    job_kind: str  # "frame_640" | "tile_1" | "tile_row" | "tiles_all"
    reason: str
    expected_gain: float
    estimated_cost_ns: int
    latest_ready_ns: int
    fallback: str = "propagate"
    roi_xyxy_px: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.job_kind not in VALID_JOB_KINDS:
            raise ValueError(
                f"Invalid job_kind '{self.job_kind}'. Expected one of {VALID_JOB_KINDS}."
            )


@dataclass(frozen=True)
class Admission:
    request_id: str
    accepted: bool
    reason: str
    predicted_ready_ns: int
    decision_ns: int
    slack_ns: int
    job_kind: str = "frame_640"


@dataclass(frozen=True)
class EvidenceResult:
    request_id: str
    source: str
    # Frame capture timestamp (evidence age is measured from capture, not completion).
    observed_ns: int
    available_ns: int
    outcome: str  # "completed" | "dropped" | "rejected" | "timeout"
    actual_cost_ns: int
    observations: tuple[InstanceObservation, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CrossingTruth:
    event_id: str
    run_id: str
    class_name: str
    crossing_ns: int
    lane_extent_px: tuple[float, float]
    piece_id: str = ""
    enter_ns: int | None = None
    exit_ns: int | None = None
    review_status: str = "verified"
