"""Unit tests for ScrapSeg core contracts and runtime configuration."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import sys

import pytest

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.config import CLASS_ID_TO_NAME, RAW_TO_YOLO_CLASS, RuntimeConfig, load_runtime_config
from scrapseg.contracts import (
    Admission,
    EvidenceRequest,
    Frame,
    InstanceObservation,
    ResourceSnapshot,
)


def test_class_mapping_remaps_steelds_a3_correctly() -> None:
    assert RAW_TO_YOLO_CLASS == {1: 0, 2: 1}
    assert CLASS_ID_TO_NAME == {0: "steel", 1: "copper"}


def test_frame_is_immutable() -> None:
    frame: Frame = Frame(
        stream_id="a3_val",
        frame_id=10,
        capture_time_ns=500_000_000,
        image_ref="a3_val_00010.jpg",
        width=3840,
        height=2160,
    )
    with pytest.raises(FrozenInstanceError):
        frame.frame_id = 11  # type: ignore[misc]


def test_evidence_request_and_admission_roundtrip() -> None:
    req: EvidenceRequest = EvidenceRequest(
        stream_id="a3_val",
        request_id="req-001",
        scope="tile",
        track_ids=(1, 2),
        kind="recheck_tile",
        job_kind="tile_1",
        reason="emerging_small_copper",
        expected_gain=0.28,
        estimated_cost_ns=8_000_000,
        latest_ready_ns=400_000_000,
        roi_xyxy_px=(100, 100, 740, 740),
    )
    snap: ResourceSnapshot = ResourceSnapshot(
        time_ns=350_000_000,
        worker_free_ns=355_000_000,
        pending_jobs=0,
        service_p50_ns=4_000_000,
        service_p95_ns=8_000_000,
        service_p99_ns=12_000_000,
        queue_capacity=1,
        device_name="RTX 5060 Laptop GPU",
    )
    predicted_ready: int = max(snap.time_ns, snap.worker_free_ns) + snap.service_p95_ns
    admission: Admission = Admission(
        request_id=req.request_id,
        accepted=predicted_ready <= req.latest_ready_ns,
        reason="within_slack",
        predicted_ready_ns=predicted_ready,
        decision_ns=snap.time_ns,
        slack_ns=req.latest_ready_ns - predicted_ready,
    )
    assert admission.accepted is True
    assert admission.slack_ns == 37_000_000


def test_crossing_truth_supports_piece_id_and_span() -> None:
    from scrapseg.contracts import CrossingTruth

    truth: CrossingTruth = CrossingTruth(
        event_id="e1",
        run_id="a3_val",
        class_name="copper",
        crossing_ns=500_000_000,
        lane_extent_px=(120.0, 260.0),
        piece_id="cu_04",
        enter_ns=480_000_000,
        exit_ns=520_000_000,
    )
    assert truth.piece_id == "cu_04"
    assert truth.enter_ns == 480_000_000
    assert truth.exit_ns == 520_000_000


def test_instance_observation_defaults() -> None:
    obs: InstanceObservation = InstanceObservation(
        stream_id="a3_val",
        frame_id=1,
        class_id=1,
        class_name="copper",
        confidence=0.92,
        bbox_xyxy_px=(10.0, 20.0, 50.0, 60.0),
    )
    assert obs.mask_polygon_px == ()
    assert obs.source_tile is None


def test_evidence_request_rejects_invalid_job_kind() -> None:
    with pytest.raises(ValueError, match="Invalid job_kind"):
        EvidenceRequest(
            stream_id="a3_val",
            request_id="bad-1",
            scope="tile",
            track_ids=(1,),
            kind="recheck_tile",
            job_kind="tiles_al",
            reason="typo",
            expected_gain=0.1,
            estimated_cost_ns=5_000_000,
            latest_ready_ns=50_000_000,
        )


def test_load_runtime_config_from_json(tmp_path: Path) -> None:
    cfg_file: Path = tmp_path / "runtime.json"
    cfg_file.write_text(
        json.dumps({"imgsz": 640, "tile_size": 512, "target_fps": 100.0}),
        encoding="utf-8",
    )
    cfg: RuntimeConfig = load_runtime_config(cfg_file)
    assert cfg.imgsz == 640
    assert cfg.tile_size == 512
    assert cfg.target_fps == 100.0
    assert cfg.queue_capacity == 1


def test_load_runtime_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_runtime_config(tmp_path / "does_not_exist.json")
