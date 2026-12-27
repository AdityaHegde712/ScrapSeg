"""ScrapSeg core package: real-time vision, tracking, and compute admission."""

from scrapseg.contracts import (
    Admission,
    CrossingTruth,
    EvidenceRequest,
    EvidenceResult,
    Frame,
    InstanceObservation,
    ResourceSnapshot,
    SortResult,
    SortTarget,
    TrackState,
)

__all__: list[str] = [
    "Admission",
    "CrossingTruth",
    "EvidenceRequest",
    "EvidenceResult",
    "Frame",
    "InstanceObservation",
    "ResourceSnapshot",
    "SortResult",
    "SortTarget",
    "TrackState",
]
