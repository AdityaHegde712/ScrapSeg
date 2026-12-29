"""Checks for evaluation matching and cross-class merging."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
from eval_multiscale_tiles import merged, score
from scrapseg.runtime.tiler import TileSpec


def test_merge_and_class_flip_accounting() -> None:
    polygon = np.array([[0, 0], [1, 0], [0, 1]])
    detections = [
        {'bbox': (300, 100, 640, 200), 'confidence': 0.7, 'class_id': 0,
         'tile': TileSpec('a', 0, 0, 640, 640, 640), 'polygon': polygon},
        {'bbox': (480, 100, 800, 200), 'confidence': 0.9, 'class_id': 1,
         'tile': TileSpec('b', 480, 0, 640, 640, 640), 'polygon': polygon},
    ]
    assert len(merged(detections, False)) == 2
    combined = merged(detections, True)
    assert len(combined) == 1 and len(combined[0]['polygons']) == 2
    values = score(combined, [(0, (300, 100, 800, 200))])
    assert values == {'tp': 0, 'fp': 1, 'fn': 1, 'class_flips': 1, 'steel_to_copper': 1}
