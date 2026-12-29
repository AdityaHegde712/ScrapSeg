"""Checks for multiscale crop labels."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
from prep_multiscale_yolo import crop_labels


def test_crop_polygon_clipping_and_class_mapping(tmp_path: Path) -> None:
    label = tmp_path / 'frame.txt'
    label.write_text('2 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n', encoding='utf-8')
    result = crop_labels(label, 1000, 1000, 400, 400)
    assert len(result) == 1
    values = result[0].split()
    assert values[0] == '1'
    assert all(0 <= float(value) <= 1 for value in values[1:])
    assert not crop_labels(label, 1000, 1000, 900, 900)
