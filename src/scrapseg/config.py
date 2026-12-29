"""Environment-agnostic repository paths and runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent
STEELDS_ROOT: Path = REPO_ROOT / "data" / "steelds"
PROCESSED_DATA_ROOT: Path = REPO_ROOT / "data" / "processed" / "steelds_a3"
RUNS_ROOT: Path = REPO_ROOT / "runs"

# Verified on SteelDS a3: no class 0 background polygons exist.
RAW_TO_YOLO_CLASS: dict[int, int] = {
    1: 0,  # steel
    2: 1,  # copper
}

CLASS_ID_TO_NAME: dict[int, str] = {
    0: "steel",
    1: "copper",
}


@dataclass(frozen=True)
class RuntimeConfig:
    imgsz: int = 640
    tile_size: int = 640
    tile_overlap_px: int = 160
    queue_capacity: int = 1
    target_fps: float = 100.0
    # Inferred from ~14.8 px/frame at 0.026 cm/px (~0.385 m/s vs 0.4-0.5 m/s spec).
    frame_interval_ns: int = 10_000_000
    actuation_lead_ms: float = 40.0
    service_quantile: str = "p95"
    seed: int = 42


def load_runtime_config(config_path: Path | None = None) -> RuntimeConfig:
    if config_path is None:
        return RuntimeConfig()

    if not config_path.exists():
        raise FileNotFoundError(f"Runtime config not found: {config_path}")

    payload: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    return RuntimeConfig(**payload)
