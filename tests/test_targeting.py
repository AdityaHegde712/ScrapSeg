"""Unit tests for box-center vs. interior-mask targeting."""

from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR: Path = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrapseg.runtime.targeting import compare_box_vs_mask


def test_concave_l_shape_box_center_misses_mask() -> None:
    l_shape: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (100.0, 0.0),
        (100.0, 20.0),
        (20.0, 20.0),
        (20.0, 100.0),
        (0.0, 100.0),
    )
    comp = compare_box_vs_mask(l_shape)
    assert comp.box_center_px == (50.0, 50.0)
    assert comp.box_center_inside_mask is False
    assert comp.offset_px > 20.0
    assert comp.clearance_radius_px > 0.0


def test_rectangle_box_center_is_inside_mask() -> None:
    rect: tuple[tuple[float, float], ...] = (
        (10.0, 10.0),
        (110.0, 10.0),
        (110.0, 60.0),
        (10.0, 60.0),
    )
    comp = compare_box_vs_mask(rect)
    assert comp.box_center_inside_mask is True
    assert comp.clearance_radius_px >= 20.0
