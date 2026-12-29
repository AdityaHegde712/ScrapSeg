"""Belt-coordinate tracker.

Boxes are stored in belt coordinates, where a piece stays still. Two looks are
compared only inside the area both could see, and the overlap is divided by the
smaller box. Plain IoU fails when the image edge cuts a piece.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from scrapseg.contracts import InstanceObservation, TrackState
from scrapseg.replay.tiles import parse_tile_name
from scrapseg.sim.config import SimConfig

Box = tuple[float, float, float, float]


@dataclass
class _Record:
    state: TrackState
    last_view: Box  # belt coordinates
    score_sums: dict[str, float]
    looks: int = 1
    committed: bool = False


class BeltTracker:
    def __init__(self, config: SimConfig, min_overlap: float = 0.8) -> None:
        if not 0.0 < min_overlap <= 1.0:
            raise ValueError("min_overlap must be in (0, 1].")
        self._config: SimConfig = config
        self._min_overlap: float = min_overlap
        self._records: dict[int, _Record] = {}
        self._next_track_id: int = 1

    def update(
        self, stream_id: str, observed_ns: int, observations: Sequence[InstanceObservation]
    ) -> tuple[int, ...]:
        """Add one job's results; returns the track IDs created or changed."""
        changed: dict[int, None] = {}  # a dict keeps the order
        matched: set[tuple[int, str | None]] = set()
        for obs in observations:
            box: Box = self._to_belt(obs.bbox_xyxy_px, observed_ns)
            view: Box = self._to_belt(self._view(obs.source_tile), observed_ns)
            track_id: int | None = self._best_match(
                stream_id, box, view, taken={tid for tid, tile in matched if tile == obs.source_tile}
            )
            if track_id is None:
                track_id = self._create(stream_id, observed_ns, box, view, obs)
            else:
                self._extend(self._records[track_id], observed_ns, box, view, obs)
            matched.add((track_id, obs.source_tile))
            changed[track_id] = None
        return tuple(changed)

    def get(self, track_id: int) -> TrackState:
        return _copy(self._records[track_id].state)

    def active(self) -> tuple[TrackState, ...]:
        return tuple(
            _copy(record.state) for record in self._records.values() if not record.committed
        )

    def is_committed(self, track_id: int) -> bool:
        return self._records[track_id].committed

    def mark_committed(self, track_id: int) -> None:
        self._records[track_id].committed = True

    def drop_passed(self, now_ns: int) -> None:
        """Forget tracks whose back edge passed the nozzles before now."""
        self._records = {
            track_id: record
            for track_id, record in self._records.items()
            if self._config.nozzle_time_ns(record.state.bbox_xyxy_px[1]) >= now_ns
        }

    def _view(self, source_tile: str | None) -> Box:
        if source_tile is None:
            return (0.0, 0.0, self._config.frame_width, self._config.frame_height)
        x0, y0 = parse_tile_name(source_tile)
        return (
            x0,
            y0,
            min(x0 + self._config.tile_size, self._config.frame_width),
            min(y0 + self._config.tile_size, self._config.frame_height),
        )

    def _to_belt(self, box: Box, time_ns: int) -> Box:
        x1, y1, x2, y2 = box
        return (
            x1,
            self._config.to_belt_y(y1, time_ns),
            x2,
            self._config.to_belt_y(y2, time_ns),
        )

    def _best_match(self, stream_id: str, box: Box, view: Box, taken: set[int]) -> int | None:
        best: tuple[float, float, int] | None = None
        for track_id, record in self._records.items():
            if record.state.stream_id != stream_id or track_id in taken:
                continue
            shared: Box = _intersect(view, record.last_view)
            overlap, iou = _overlap_and_iou(
                _intersect(box, shared), _intersect(record.state.bbox_xyxy_px, shared)
            )
            if overlap < self._min_overlap:
                continue
            # A small box inside a big one overlaps both fully, so IoU picks the winner.
            # Ties: larger overlap, then the lowest track ID.
            candidate: tuple[float, float, int] = (iou, overlap, -track_id)
            if best is None or candidate > best:
                best = candidate
        return None if best is None else -best[2]

    def _create(
        self, stream_id: str, observed_ns: int, box: Box, view: Box, obs: InstanceObservation
    ) -> int:
        track_id: int = self._next_track_id
        self._next_track_id += 1
        scores: dict[str, float] = _scores(obs)
        state: TrackState = TrackState(
            stream_id=stream_id,
            track_id=track_id,
            last_seen_ns=observed_ns,
            class_evidence=dict(scores),
            bbox_xyxy_px=box,
            coordinate_frame="belt_px",
            position=_centre(box),
            velocity=(0.0, 0.0),
            uncertainty=1.0 - max(scores.values()),
        )
        self._records[track_id] = _Record(state=state, last_view=view, score_sums=scores)
        return track_id

    def _extend(
        self, record: _Record, observed_ns: int, box: Box, view: Box, obs: InstanceObservation
    ) -> None:
        state: TrackState = record.state
        if observed_ns != state.last_seen_ns:
            state.age_frames += 1
        state.last_seen_ns = observed_ns
        state.bbox_xyxy_px = _merge_sides(state.bbox_xyxy_px, box, view)
        state.position = _centre(state.bbox_xyxy_px)

        record.last_view = view
        record.looks += 1
        for name, score in _scores(obs).items():
            record.score_sums[name] = record.score_sums.get(name, 0.0) + score
        state.class_evidence = {
            name: total / record.looks for name, total in record.score_sums.items()
        }
        state.uncertainty = 1.0 - max(state.class_evidence.values())


def _scores(obs: InstanceObservation) -> dict[str, float]:
    return dict(obs.class_scores) if obs.class_scores else {obs.class_name: obs.confidence}


def _copy(state: TrackState) -> TrackState:
    return replace(state, class_evidence=dict(state.class_evidence))


def _centre(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _merge_sides(old: Box, new: Box, view: Box) -> Box:
    """Use the new box, unless the piece is known to reach outside this view.

    A cut on one side can move the others too (only the tail of a slanted piece
    is left in view), so a partial look can only make the box larger.
    """
    if _intersect(old, view) == old:
        return new
    return (
        min(old[0], new[0]),
        min(old[1], new[1]),
        max(old[2], new[2]),
        max(old[3], new[3]),
    )


def _intersect(a: Box, b: Box) -> Box:
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlap_and_iou(a: Box, b: Box) -> tuple[float, float]:
    """The overlap divided by the smaller box, and by the combined area."""
    area_a, area_b = _area(a), _area(b)
    smaller: float = min(area_a, area_b)
    if smaller <= 0.0:
        return 0.0, 0.0
    overlap: float = _area(_intersect(a, b))
    return overlap / smaller, overlap / (area_a + area_b - overlap)
