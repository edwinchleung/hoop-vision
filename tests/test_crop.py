"""Padded, stabilized shooter crop from locked person boxes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hoop_vision.ingest.crop import (
    crop_shooter_boxes,
    load_crop_sidecar,
    save_crop_sidecar,
)
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.qa.evaluate import evaluate_run
from hoop_vision.qa.fixtures import FRAME_COUNT, FRAME_HEIGHT, FRAME_WIDTH, good_run
from hoop_vision.qa.metrics import crop_jitter_rms
from hoop_vision.qa.thresholds import DEFAULT_THRESHOLDS

PAD_FRACTION = 0.20


def _box(x1: float, y1: float, x2: float, y2: float) -> PersonBox:
    """Build a person box from xyxy corners."""
    return PersonBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _xyxy(box: PersonBox) -> tuple[float, float, float, float]:
    """Return box corners as a tuple."""
    return (box.x1, box.y1, box.x2, box.y2)


def _width(box: PersonBox) -> float:
    """Return box width."""
    return box.x2 - box.x1


def _height(box: PersonBox) -> float:
    """Return box height."""
    return box.y2 - box.y1


def _contains(outer: PersonBox, inner: PersonBox) -> bool:
    """Return True when outer fully contains inner, including edges."""
    return (
        outer.x1 <= inner.x1
        and outer.y1 <= inner.y1
        and outer.x2 >= inner.x2
        and outer.y2 >= inner.y2
    )


def _inside_frame(box: PersonBox, frame_width: int, frame_height: int) -> bool:
    """Return True when the box lies fully inside the frame."""
    return (
        box.x1 >= 0.0
        and box.y1 >= 0.0
        and box.x2 <= float(frame_width)
        and box.y2 <= float(frame_height)
    )


def _pad_box(box: PersonBox, pad_fraction: float = PAD_FRACTION) -> PersonBox:
    """Pad a box by pad_fraction of width and height on each side."""
    pad_x = pad_fraction * _width(box)
    pad_y = pad_fraction * _height(box)
    return _box(box.x1 - pad_x, box.y1 - pad_y, box.x2 + pad_x, box.y2 + pad_y)


def _center_jitter(boxes: list[PersonBox]) -> float:
    """Return RMS frame-to-frame displacement of box centers."""
    xyxy = np.array([box.as_xyxy() for box in boxes], dtype=np.float64)
    return crop_jitter_rms(xyxy)


def _jittery_lock(frame_count: int = FRAME_COUNT) -> list[PersonBox]:
    """Return a slowly drifting shooter box with per-frame edge jitter."""
    boxes: list[PersonBox] = []
    jitter = (0.0, 2.4, -2.1, 1.8, -2.6, 2.2, -1.7, 2.0)
    for t in range(frame_count):
        x1 = 36.0 + 0.5 * t + jitter[t % len(jitter)]
        y1 = 16.0 + 0.25 * t - 0.6 * jitter[t % len(jitter)]
        boxes.append(_box(x1, y1, x1 + 52.0, y1 + 96.0))
    return boxes


def test_padding_increases_width_and_height() -> None:
    """Default 0.20 pad turns a 100x200 box into 140x280 before clipping."""
    shooter = _box(40.0, 40.0, 140.0, 240.0)
    crops = crop_shooter_boxes([shooter], frame_width=400, frame_height=400)

    assert len(crops) == 1
    assert _width(crops[0]) == pytest.approx(140.0)
    assert _height(crops[0]) == pytest.approx(280.0)
    assert _width(crops[0]) > _width(shooter)
    assert _height(crops[0]) > _height(shooter)


def test_stabilization_lowers_crop_center_jitter() -> None:
    """A jittery lock has lower crop-center jitter after stabilization."""
    locked = _jittery_lock()
    padded = [_pad_box(box) for box in locked]
    crops = crop_shooter_boxes(locked, frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)

    assert _center_jitter(crops) < _center_jitter(padded)


def test_stabilized_crops_contain_original_shooter_box() -> None:
    """Every stabilized crop still contains the original locked shooter box."""
    locked = _jittery_lock()
    crops = crop_shooter_boxes(locked, frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)

    assert len(crops) == len(locked)
    for crop, original in zip(crops, locked, strict=True):
        assert _contains(crop, original)


def test_crops_stay_inside_the_frame() -> None:
    """Padded crops that would leave the frame are clipped to the frame."""
    locked = [
        _box(2.0, 2.0, 40.0, 90.0),
        _box(90.0, 40.0, 126.0, 126.0),
        _box(4.0, 4.0, 50.0, 100.0),
    ]
    crops = crop_shooter_boxes(locked, frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)

    for crop in crops:
        assert _inside_frame(crop, FRAME_WIDTH, FRAME_HEIGHT)
        assert crop.x2 > crop.x1
        assert crop.y2 > crop.y1


def test_degenerate_crop_raises() -> None:
    """A box that is empty after rebuild and clip raises ValueError."""
    empty = _box(10.0, 10.0, 10.0, 40.0)

    with pytest.raises(ValueError):
        crop_shooter_boxes([empty], frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)


def test_crop_json_round_trip(tmp_path: Path) -> None:
    """Writer and reader round-trip crop.json under an injectable processed root."""
    locked = _jittery_lock()
    crops = crop_shooter_boxes(locked, frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)
    processed_root = tmp_path / "processed"

    path = save_crop_sidecar(
        "shot-crop-001",
        "run-001",
        locked,
        crops,
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
        processed_root=processed_root,
    )
    loaded = load_crop_sidecar(
        "shot-crop-001",
        "run-001",
        processed_root=processed_root,
    )

    assert path == processed_root / "shot-crop-001" / "run-001" / "crop.json"
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["shot_id"] == "shot-crop-001"
    assert payload["run_id"] == "run-001"
    assert payload["frame_width"] == FRAME_WIDTH
    assert payload["frame_height"] == FRAME_HEIGHT
    assert payload["shooter_boxes"] == [list(_xyxy(box)) for box in locked]
    assert payload["crop_boxes"] == [list(_xyxy(box)) for box in crops]
    assert loaded.shooter_boxes == locked
    assert loaded.crop_boxes == crops
    assert loaded.frame_width == FRAME_WIDTH
    assert loaded.frame_height == FRAME_HEIGHT
    assert not (path.parent / "meta.json").exists()
    assert not (path.parent / "pose.npz").exists()


def test_crop_qa_metrics_meet_thresholds(tmp_path: Path) -> None:
    """Stabilized crops from a jittery lock meet crop QA thresholds."""
    locked = _jittery_lock()
    crops = crop_shooter_boxes(locked, frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)
    dummy = good_run()
    crop_xyxy = np.array([box.as_xyxy() for box in crops], dtype=np.float64)
    lock_xyxy = np.array([box.as_xyxy() for box in locked], dtype=np.float64)

    report = evaluate_run(
        run_id="qa-crop",
        pred_boxes=crop_xyxy,
        label_boxes=lock_xyxy,
        track_ids=dummy.track_ids,
        crop_boxes=crop_xyxy,
        keypoints=dummy.keypoints,
        scores=dummy.scores,
        overlay_frames=dummy.overlay_frames,
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
        output_root=tmp_path,
    )

    assert report.metrics["crop_jitter_rms"] <= DEFAULT_THRESHOLDS.max_crop_jitter_rms
    assert report.metrics["body_in_frame_ratio"] >= DEFAULT_THRESHOLDS.min_body_in_frame_ratio
    assert (tmp_path / "qa-crop" / "report.json").is_file()
