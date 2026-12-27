"""Runtime admission gate and native-resolution tiling utilities."""

from scrapseg.runtime.admission import ComputeAdmissionGate
from scrapseg.runtime.tiler import TileSpec, extract_tiles, map_bbox_to_frame, map_polygon_to_frame

__all__: list[str] = [
    "ComputeAdmissionGate",
    "TileSpec",
    "extract_tiles",
    "map_bbox_to_frame",
    "map_polygon_to_frame",
]
