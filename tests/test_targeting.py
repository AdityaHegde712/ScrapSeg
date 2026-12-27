"""Unit tests for box-center vs. interior-mask targeting (PR #7 fixes)."""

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
    assert 0.0 < comp.clearance_radius_px <= 15.0


def test_rectangle_clearance_bounded_and_centered() -> None:
    rect: tuple[tuple[float, float], ...] = (
        (10.0, 10.0),
        (110.0, 10.0),
        (110.0, 60.0),
        (10.0, 60.0),
    )
    comp = compare_box_vs_mask(rect)
    assert comp.box_center_inside_mask is True
    assert 20.0 <= comp.clearance_radius_px <= 27.0


def test_square_target_lands_at_center_not_corner() -> None:
    square: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (300.0, 0.0),
        (300.0, 300.0),
        (0.0, 300.0),
    )
    comp = compare_box_vs_mask(square)
    assert comp.box_center_inside_mask is True
    assert comp.offset_px <= 5.0
    assert 140.0 <= comp.clearance_radius_px <= 156.0


def test_long_thin_bar_picks_center_not_end() -> None:
    bar: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (300.0, 0.0),
        (300.0, 40.0),
        (0.0, 40.0),
    )
    comp = compare_box_vs_mask(bar)
    assert comp.box_center_inside_mask is True
    assert comp.offset_px <= 5.0
    assert 18.0 <= comp.clearance_radius_px <= 22.0
