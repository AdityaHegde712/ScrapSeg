"""Made-up pieces with perfect predictions, and their truth."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scrapseg.config import CLASS_ID_TO_NAME
from scrapseg.contracts import CrossingTruth, Frame, InstanceObservation
from scrapseg.replay.tiles import resolve_tiles
from scrapseg.sim.config import SimConfig

Box = tuple[float, float, float, float]

_CLASS_NAME_TO_ID: dict[str, int] = {name: class_id for class_id, name in CLASS_ID_TO_NAME.items()}


@dataclass(frozen=True)
class MockPiece:
    piece_id: str
    class_name: str  # "steel" | "copper"
    x1: float
    x2: float
    length_px: float
    enter_image_ns: int  # front edge at y = 0, measured from the start of the run
    split: bool = False  # report as a left half and a right half


class MockBackend:
    def __init__(self, runs: Mapping[str, Sequence[MockPiece]], config: SimConfig) -> None:
        self._runs: dict[str, tuple[MockPiece, ...]] = {
            run_id: tuple(pieces) for run_id, pieces in runs.items()
        }
        self._config: SimConfig = config

    def predict(
        self,
        run_id: str,
        frame: Frame,
        job_kind: str,
        roi_xyxy_px: tuple[int, int, int, int] | None,
    ) -> tuple[InstanceObservation, ...]:
        views: list[tuple[str | None, Box]] = [
            (tile.tile_id, (tile.x0, tile.y0, tile.x0 + tile.valid_w, tile.y0 + tile.valid_h))
            for tile in resolve_tiles(job_kind, roi_xyxy_px, self._config)
        ]
        if job_kind == "frame_640":
            views = [(None, (0, 0, self._config.frame_width, self._config.frame_height))]

        run_time_ns: int = frame.frame_id * self._config.frame_interval_ns
        observations: list[InstanceObservation] = []
        for source_tile, view in views:
            for piece in self._runs[run_id]:
                for box in self._boxes(piece, run_time_ns):
                    seen: Box = (
                        max(box[0], view[0]),
                        max(box[1], view[1]),
                        min(box[2], view[2]),
                        min(box[3], view[3]),
                    )
                    if seen[0] >= seen[2] or seen[1] >= seen[3]:
                        continue
                    observations.append(
                        InstanceObservation(
                            stream_id=frame.stream_id,
                            frame_id=frame.frame_id,
                            class_id=_CLASS_NAME_TO_ID[piece.class_name],
                            class_name=piece.class_name,
                            confidence=1.0,
                            bbox_xyxy_px=seen,
                            source_tile=source_tile,
                        )
                    )
        return tuple(observations)

    def _boxes(self, piece: MockPiece, run_time_ns: int) -> list[Box]:
        since_entry_ns: int = run_time_ns - piece.enter_image_ns
        front: float = (
            self._config.belt_px_per_frame * since_entry_ns / self._config.frame_interval_ns
        )
        back: float = front - piece.length_px
        if not piece.split:
            return [(piece.x1, back, piece.x2, front)]
        middle: float = (piece.x1 + piece.x2) / 2
        return [(piece.x1, back, middle, front), (middle, back, piece.x2, front)]


def mock_truth(
    run_id: str, pieces: Sequence[MockPiece], config: SimConfig
) -> tuple[CrossingTruth, ...]:
    """When each piece passes the bottom edge of the image, from the start of the run."""
    height: int = config.frame_height
    return tuple(
        CrossingTruth(
            event_id=f"{run_id}:{piece.piece_id}",
            run_id=run_id,
            class_name=piece.class_name,
            crossing_ns=piece.enter_image_ns + config.travel_ns(height + piece.length_px / 2),
            lane_extent_px=(piece.x1, piece.x2),
            piece_id=piece.piece_id,
            enter_ns=piece.enter_image_ns + config.travel_ns(height),
            exit_ns=piece.enter_image_ns + config.travel_ns(height + piece.length_px),
        )
        for piece in pieces
    )
