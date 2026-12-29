"""Unit tests for ComputeAdmissionGate (including all PR #6 bug fixes) and tiler."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.contracts import EvidenceRequest
from scrapseg.runtime import (
    ComputeAdmissionGate,
    extract_tiles,
    map_bbox_to_frame,
    map_polygon_to_frame,
)


def make_request(
    req_id: str,
    latest_ready_ns: int,
    cost_ns: int = 10_000_000,
    job_kind: str = "frame_640",
) -> EvidenceRequest:
    return EvidenceRequest(
        stream_id="default",
        request_id=req_id,
        scope="tile",
        track_ids=(1,),
        kind="recheck_tile",
        job_kind=job_kind,
        reason="unit_test",
        expected_gain=0.25,
        estimated_cost_ns=cost_ns,
        latest_ready_ns=latest_ready_ns,
    )


def test_admission_accepts_when_slack_is_positive() -> None:
    gate: ComputeAdmissionGate = ComputeAdmissionGate(
        queue_capacity=1, default_service_ns=10_000_000
    )
    adm = gate.evaluate(make_request("r1", latest_ready_ns=50_000_000), now_ns=10_000_000)
    assert adm.accepted is True
    assert adm.reason == "accepted"
    assert adm.slack_ns == 30_000_000


def test_admission_rejects_past_deadline() -> None:
    gate: ComputeAdmissionGate = ComputeAdmissionGate()
    adm = gate.evaluate(make_request("r1", latest_ready_ns=10_000_000), now_ns=10_000_000)
    assert adm.accepted is False
    assert adm.reason == "past_deadline"


def test_admission_rejects_insufficient_slack() -> None:
    gate: ComputeAdmissionGate = ComputeAdmissionGate(default_service_ns=20_000_000)
    adm = gate.evaluate(make_request("r1", latest_ready_ns=25_000_000), now_ns=10_000_000)
    assert adm.accepted is False
    assert adm.reason == "insufficient_slack"
    assert adm.slack_ns < 0


def test_admission_rejects_when_queue_full() -> None:
    gate: ComputeAdmissionGate = ComputeAdmissionGate(
        queue_capacity=1, default_service_ns=10_000_000
    )
    first = gate.evaluate(make_request("r1", latest_ready_ns=100_000_000), now_ns=0)
    gate.reserve(first, now_ns=0)
    second = gate.evaluate(make_request("r2", latest_ready_ns=100_000_000), now_ns=1_000_000)
    gate.reserve(second, now_ns=1_000_000)
    third = gate.evaluate(make_request("r3", latest_ready_ns=100_000_000), now_ns=2_000_000)
    assert third.accepted is False
    assert third.reason == "queue_full"


def test_pr6_bug1_complete_preserves_queued_job() -> None:
    gate: ComputeAdmissionGate = ComputeAdmissionGate(
        queue_capacity=1, default_service_ns=15_000_000
    )
    a = gate.evaluate(make_request("A", latest_ready_ns=100_000_000, cost_ns=15_000_000), now_ns=0)
    gate.reserve(a, now_ns=0)
    b = gate.evaluate(
        make_request("B", latest_ready_ns=100_000_000, cost_ns=15_000_000), now_ns=1_000_000
    )
    assert b.predicted_ready_ns == 30_000_000
    gate.reserve(b, now_ns=1_000_000)

    gate.complete("A", actual_cost_ns=15_000_000, finished_ns=15_000_000)
    c = gate.evaluate(
        make_request("C", latest_ready_ns=31_000_000, cost_ns=15_000_000), now_ns=16_000_000
    )
    assert c.accepted is False
    assert c.reason == "insufficient_slack"
    assert c.predicted_ready_ns == 45_000_000


def test_pr6_bug2_overrunning_job_stays_busy_until_complete() -> None:
    gate: ComputeAdmissionGate = ComputeAdmissionGate(
        queue_capacity=1, default_service_ns=15_000_000
    )
    a = gate.evaluate(make_request("A", latest_ready_ns=100_000_000, cost_ns=15_000_000), now_ns=0)
    gate.reserve(a, now_ns=0)

    # At 20 ms, A has overrun its 15 ms estimate and complete() has not fired yet.
    snap = gate.snapshot(now_ns=20_000_000)
    assert snap.worker_free_ns == 20_000_000

    b = gate.evaluate(
        make_request("B", latest_ready_ns=100_000_000, cost_ns=15_000_000), now_ns=20_000_000
    )
    assert b.predicted_ready_ns == 35_000_000
    gate.reserve(b, now_ns=20_000_000)

    c = gate.evaluate(
        make_request("C", latest_ready_ns=100_000_000, cost_ns=15_000_000), now_ns=21_000_000
    )
    assert c.accepted is False
    assert c.reason == "queue_full"


def test_pr6_bug3_separate_histories_per_job_kind() -> None:
    gate: ComputeAdmissionGate = ComputeAdmissionGate(
        default_service_ns=5_000_000,
        default_service_ns_by_kind={"tile_1": 5_000_000, "tiles_all": 115_000_000},
    )
    for i in range(20):
        req_id: str = f"all-{i}"
        adm = gate.evaluate(
            make_request(
                req_id,
                latest_ready_ns=i * 120_000_000 + 500_000_000,
                cost_ns=115_000_000,
                job_kind="tiles_all",
            ),
            now_ns=i * 120_000_000,
        )
        gate.reserve(adm, now_ns=i * 120_000_000)
        gate.complete(req_id, actual_cost_ns=115_000_000, finished_ns=i * 120_000_000 + 115_000_000)

    single = gate.evaluate(
        make_request("t1", latest_ready_ns=2_450_000_000, cost_ns=5_000_000, job_kind="tile_1"),
        now_ns=2_400_000_000,
    )
    assert single.accepted is True
    assert single.predicted_ready_ns == 2_405_000_000


def test_reserve_uses_decision_time_when_delayed() -> None:
    gate: ComputeAdmissionGate = ComputeAdmissionGate(
        queue_capacity=1, default_service_ns=15_000_000
    )
    a = gate.evaluate(make_request("A", latest_ready_ns=100_000_000, cost_ns=15_000_000), now_ns=0)
    gate.reserve(a, now_ns=0)
    b = gate.evaluate(
        make_request("B", latest_ready_ns=100_000_000, cost_ns=15_000_000), now_ns=20_000_000
    )
    gate.reserve(b, now_ns=24_000_000)
    # B must stay booked as 15 ms, not 11 ms.
    assert gate.snapshot(now_ns=24_000_000).worker_free_ns == 39_000_000


def test_admission_writes_jsonl_event_log(tmp_path: Path) -> None:
    log_path: Path = tmp_path / "admission_events.jsonl"
    gate: ComputeAdmissionGate = ComputeAdmissionGate(event_log_path=log_path)
    adm = gate.evaluate(make_request("r1", latest_ready_ns=50_000_000), now_ns=0)
    gate.reserve(adm, now_ns=0)
    gate.complete("r1", actual_cost_ns=12_000_000, finished_ns=12_000_000)

    lines: list[dict[str, object]] = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["event"] for row in lines] == ["evaluate", "reserve", "complete"]


def test_extract_tiles_4k_matches_profile_count_and_unmaps() -> None:
    dummy: np.ndarray = np.zeros((2160, 3840, 3), dtype=np.uint8)
    tiles = extract_tiles(dummy, tile_size=640, overlap_px=64)
    assert len(tiles) == 28

    last_spec, last_crop = tiles[-1]
    assert last_crop.shape == (640, 640, 3)

    bbox = map_bbox_to_frame((10.0, 20.0, 100.0, 120.0), last_spec, 3840, 2160)
    assert bbox[0] == pytest.approx(10.0 + last_spec.x0)
    assert bbox[1] == pytest.approx(20.0 + last_spec.y0)

    poly = map_polygon_to_frame(((5.0, 6.0), (50.0, 60.0)), last_spec, 3840, 2160)
    assert poly[0] == (5.0 + last_spec.x0, 6.0 + last_spec.y0)


def test_new_tile_layout() -> None:
    from scrapseg.runtime.tiler import grid_origins, snap_roi_origin, extract_tile_row

    assert snap_roi_origin(0, 0, 3840, 2160) == (0, 0)
    assert snap_roi_origin(700, 700, 3840, 2160) == (320, 320)
    assert snap_roi_origin(9999, 9999, 3840, 2160) == (3200, 1520)
    xs, ys = grid_origins(3840, 2160)
    assert len(xs) * len(ys) == 231
    assert ys[-2:] == [1440, 1520]
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    row = extract_tile_row(frame)
    tiles = extract_tiles(frame, overlap_px=160)
    assert [spec.x0 for spec, _ in row] == [0, 480, 960, 1440, 1920, 2400, 2880, 3200]
    assert len(tiles) == 40
    assert sorted({spec.y0 for spec, _ in tiles}) == [0, 480, 960, 1440, 1520]


def test_overlap_merge() -> None:
    from scrapseg.runtime.tiler import TileDetection, TileSpec, merge_tile_detections

    left = TileSpec('left', 0, 0, 640, 640, 640)
    right = TileSpec('right', 480, 0, 640, 640, 640)
    a = TileDetection((300, 100, 640, 200), 0.8, 1, left)
    b = TileDetection((480, 100, 800, 200), 0.9, 1, right)
    other = TileDetection((480, 100, 800, 200), 0.7, 2, right)
    disjoint = TileDetection((900, 300, 1000, 400), 0.6, 1, right)
    merged = merge_tile_detections([a, b, other, disjoint])
    assert len(merged) == 3
    assert merged[0].bbox == (300, 100, 800, 200)
    assert merged[0].confidence == 0.9


def test_crop_keys_distinguish_rows() -> None:
    from scrapseg.runtime.tiler import extract_tile_row

    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    top = extract_tiles(frame, overlap_px=160)[0][0]
    row = extract_tile_row(frame, y0=960)[0][0]
    assert top.crop_key == (0, 0)
    assert row.crop_key == (0, 960)


def test_smaller_overlap_merges_different_heights() -> None:
    from scrapseg.runtime.tiler import TileDetection, TileSpec, merge_tile_detections

    left = TileSpec('left', 0, 0, 640, 640, 640)
    right = TileSpec('right', 480, 0, 640, 640, 640)
    a = TileDetection((300, 100, 640, 300), 0.8, 1, left)
    b = TileDetection((480, 140, 800, 220), 0.9, 1, right)
    other = TileDetection((480, 140, 800, 220), 0.7, 2, right)
    disjoint = TileDetection((800, 400, 900, 500), 0.6, 1, right)
    assert len(merge_tile_detections([a, b, other, disjoint])) == 3


def test_default_overlap_matches_layout() -> None:
    from scrapseg.config import RuntimeConfig

    assert RuntimeConfig().tile_overlap_px == 160


def test_class_agnostic_tile_merge() -> None:
    from scrapseg.runtime.tiler import TileDetection, TileSpec, merge_tile_detections

    left = TileSpec('left', 0, 0, 640, 640, 640)
    right = TileSpec('right', 480, 0, 640, 640, 640)
    steel = TileDetection((300, 100, 640, 200), 0.7, 0, left)
    copper = TileDetection((480, 100, 800, 200), 0.9, 1, right)
    assert len(merge_tile_detections([steel, copper])) == 2
    merged = merge_tile_detections([steel, copper], class_agnostic=True)
    assert len(merged) == 1
    assert merged[0].class_id == 1
    assert merged[0].bbox == (300, 100, 800, 200)
