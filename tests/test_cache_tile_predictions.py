"""Tests for prediction-cache serialization."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from cache_tile_predictions import build_parser, predictions


def test_cache_defaults_and_rounds_coordinates() -> None:
    assert build_parser().parse_args([]).confidence == 0.1
    box = SimpleNamespace(cls=torch.tensor([1]), conf=torch.tensor([0.123456]),
                          xyxy=torch.tensor([[1.234, 2.345, 3.456, 4.567]]))
    result = SimpleNamespace(boxes=[box], masks=SimpleNamespace(
        xy=[np.array([[1.234, 2.345], [3.456, 4.567]])]))
    detection = predictions(result)[0]
    assert detection['bbox_xyxy'] == [1.23, 2.35, 3.46, 4.57]
    assert detection['polygon_xy'] == [[1.23, 2.35], [3.46, 4.57]]
    assert abs(detection['confidence'] - 0.123456) < 0.000001
