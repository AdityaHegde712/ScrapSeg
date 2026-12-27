"""Unit tests for ComputeAdmissionGate and native-resolution tiler."""

from __future__ import annotations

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


def make_request(req_id: str, latest_ready_ns: int, cost_ns: int = 10_000_000) -> EvidenceRequest:
    return EvidenceRequest(
        request_id=req_id,
        scope="tile",
        track_ids=(1,),
        kind="recheck_tile",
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


def test_admission_updates_service_quantiles_on_complete() -> None:
    gate: ComputeAdmissionGate = ComputeAdmissionGate(default_service_ns=5_000_000)
    for cost in (4_000_000, 6_000_000, 8_000_000, 12_000_000, 20_000_000):
        gate.complete(actual_cost_ns=cost, finished_ns=50_000_000)

    snap = gate.snapshot(now_ns=50_000_000)
    assert snap.service_p50_ns == 8_000_000
    assert snap.service_p95_ns == 20_000_000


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
