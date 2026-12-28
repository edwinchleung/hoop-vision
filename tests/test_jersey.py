"""Jersey-number reader tests (no real weights or network)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hoop_vision.ingest.detect import _predict_boxes
from hoop_vision.ingest.jersey import (
    JerseyReader,
    crop_jersey_region,
    load_jersey_reader,
    read_jersey_crop,
    read_jersey_number,
    resolve_jersey_weights,
)
from hoop_vision.ingest.phone import PersonBox


class _StubBoxes:
    def __init__(self, xyxy: list[list[float]], conf: list[float], cls: list[int]) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float64).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float64).reshape(-1)


class _StubResult:
    def __init__(self, boxes: _StubBoxes) -> None:
        self.boxes = boxes


class _StubJerseyYolo:
    def __init__(self, number: int, confidence: float) -> None:
        self.names = {number: str(number)}
        self._result = _StubResult(
            _StubBoxes(xyxy=[[1.0, 1.0, 8.0, 8.0]], conf=[confidence], cls=[number])
        )

    def __call__(self, _crop: np.ndarray, verbose: bool = False) -> list[_StubResult]:
        del verbose
        return [self._result]


def _box(x1: float, y1: float, x2: float, y2: float) -> PersonBox:
    return PersonBox(x1=x1, y1=y1, x2=x2, y2=y2)


def test_missing_jersey_weights_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing jersey model weights"):
        resolve_jersey_weights(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_jersey_reader(tmp_path)


def test_prefers_pt_over_onnx(tmp_path: Path) -> None:
    (tmp_path / "jersey-number.onnx").write_bytes(b"onnx")
    (tmp_path / "jersey-number.pt").write_bytes(b"pt")
    assert resolve_jersey_weights(tmp_path).name == "jersey-number.pt"


def test_uses_onnx_when_pt_missing(tmp_path: Path) -> None:
    onnx = tmp_path / "jersey-number.onnx"
    onnx.write_bytes(b"onnx")
    assert resolve_jersey_weights(tmp_path) == onnx


def test_mocked_reader_returns_number_and_confidence() -> None:
    reader = JerseyReader(weights_path=Path("jersey-number.pt"), model=_StubJerseyYolo(23, 0.88))
    crop = np.zeros((40, 30, 3), dtype=np.uint8)
    number, confidence = read_jersey_crop(reader, crop)
    assert number == 23
    assert confidence == pytest.approx(0.88)


def test_read_jersey_number_on_frame() -> None:
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    reader = JerseyReader(weights_path=Path("jersey-number.pt"), model=_StubJerseyYolo(7, 0.75))
    number, confidence = read_jersey_number(reader, frame, _box(50.0, 20.0, 150.0, 180.0))
    assert number == 7
    assert confidence == pytest.approx(0.75)


def test_crop_stays_inside_frame_bounds() -> None:
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    crop = crop_jersey_region(frame, _box(-10.0, -5.0, 130.0, 110.0))
    assert crop.shape[0] <= frame.shape[0]
    assert crop.shape[1] <= frame.shape[1]
    assert crop.shape[0] > 0
    assert crop.shape[1] > 0


def test_predict_boxes_parsable_for_jersey() -> None:
    """Stub matches detect._predict_boxes contract used by the jersey reader."""
    model = _StubJerseyYolo(30, 0.9)
    crop = np.zeros((20, 20, 3), dtype=np.uint8)
    rows = _predict_boxes(model, crop)
    assert len(rows) == 1
    assert rows[0][1] == pytest.approx(0.9)
    assert rows[0][2] == "30"
