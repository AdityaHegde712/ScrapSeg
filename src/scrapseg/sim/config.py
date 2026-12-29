"""Simulator settings and belt geometry.

Belt coordinates move with the belt (`y - speed * time`), so a piece keeps the
same belt position for its whole trip.
"""

from __future__ import annotations

from dataclasses import dataclass

from scrapseg.config import RuntimeConfig


@dataclass(frozen=True)
class SimConfig:
    frame_width: int = 3840
    frame_height: int = 2160
    tile_size: int = 640
    tile_overlap_px: int = 160
    tile_step_px: int = 160  # grid that tile corners snap to
    frame_interval_ns: int = 10_000_000
    belt_px_per_frame: float = 14.8
    cm_per_px: float = 0.026
    nozzle_offset_cm: float = 10.0  # assumed: distance from image edge to nozzles
    nozzle_pitch_px: float = 24.0
    nozzle_count: int = 160
    actuation_lead_ns: int = 40_000_000
    pulse_pad_ns: int = 5_000_000  # assumed
    nozzle_cooldown_ns: int = 5_000_000  # assumed: rest between two pulses on one nozzle
    eject_coverage: float = 0.5  # assumed

    @classmethod
    def from_runtime(cls, runtime: RuntimeConfig) -> SimConfig:
        return cls(
            tile_size=runtime.tile_size,
            tile_overlap_px=runtime.tile_overlap_px,
            frame_interval_ns=runtime.frame_interval_ns,
            actuation_lead_ns=round(runtime.actuation_lead_ms * 1_000_000),
        )

    def travel_ns(self, distance_px: float) -> int:
        return round(distance_px * self.frame_interval_ns / self.belt_px_per_frame)

    def to_belt_y(self, y_px: float, time_ns: int) -> float:
        return y_px - self.belt_px_per_frame * time_ns / self.frame_interval_ns

    def nozzle_time_ns(self, belt_y: float) -> int:
        """When a point at this belt position reaches the nozzles."""
        return self.travel_ns(self.frame_height + self.nozzle_offset_cm / self.cm_per_px - belt_y)
