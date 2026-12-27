"""Pad and stabilize locked shooter boxes into a full-body crop."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.data.schema import DEFAULT_PROCESSED_ROOT, require_path_id
from hoop_vision.ingest.phone import PersonBox

DEFAULT_PAD_FRACTION = 0.20
SMOOTH_ALPHA = 0.35


@dataclass(frozen=True, slots=True)
class CropSidecar:
    """Original lock boxes and padded crop boxes for one run."""

    shot_id: str
    run_id: str
    frame_width: int
    frame_height: int
    shooter_boxes: list[PersonBox]
    crop_boxes: list[PersonBox]


def crop_shooter_boxes(
    boxes: Sequence[PersonBox] | np.ndarray,
    frame_width: int,
    frame_height: int,
    pad_fraction: float = DEFAULT_PAD_FRACTION,
) -> list[PersonBox]:
    """Pad locked shooter boxes, stabilize center and size, and clip to the frame."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive")
    if pad_fraction < 0.0:
        raise ValueError("pad_fraction must be non-negative")

    shooter_boxes = _as_person_boxes(boxes)
    if not shooter_boxes:
        raise ValueError("boxes must include at least one frame")

    crops: list[PersonBox] = []
    previous: tuple[float, float, float, float] | None = None
    for original in shooter_boxes:
        padded = _pad_box(original, pad_fraction)
        cx, cy, width, height = _center_size(padded)
        if previous is not None:
            prev_cx, prev_cy, prev_w, prev_h = previous
            cx = _ema(cx, prev_cx)
            cy = _ema(cy, prev_cy)
            width = _ema(width, prev_w)
            height = _ema(height, prev_h)
        previous = (cx, cy, width, height)
        crop = _box_from_center_size(cx, cy, width, height)
        crop = _expand_to_contain(crop, original)
        crop = _clip_to_frame(crop, frame_width, frame_height)
        _require_positive_area(crop)
        crops.append(crop)
    return crops


def save_crop_sidecar(
    shot_id: str,
    run_id: str,
    shooter_boxes: Sequence[PersonBox],
    crop_boxes: Sequence[PersonBox],
    *,
    frame_width: int,
    frame_height: int,
    processed_root: Path | None = None,
) -> Path:
    """Write optional crop.json next to track.json for one run."""
    shot_id = require_path_id(shot_id, "shot_id")
    run_id = require_path_id(run_id, "run_id")
    if len(shooter_boxes) != len(crop_boxes):
        raise ValueError("shooter_boxes and crop_boxes must have the same length")
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    run_dir = root / shot_id / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "crop.json"
    payload = {
        "shot_id": shot_id,
        "run_id": run_id,
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "shooter_boxes": [box.as_xyxy() for box in shooter_boxes],
        "crop_boxes": [box.as_xyxy() for box in crop_boxes],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_crop_sidecar(
    shot_id: str,
    run_id: str,
    *,
    processed_root: Path | None = None,
) -> CropSidecar:
    """Read original lock boxes and crop boxes from optional crop.json."""
    shot_id = require_path_id(shot_id, "shot_id")
    run_id = require_path_id(run_id, "run_id")
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    path = root / shot_id / run_id / "crop.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return CropSidecar(
        shot_id=str(payload["shot_id"]),
        run_id=str(payload["run_id"]),
        frame_width=int(payload["frame_width"]),
        frame_height=int(payload["frame_height"]),
        shooter_boxes=person_boxes_from_xyxy(payload["shooter_boxes"]),
        crop_boxes=person_boxes_from_xyxy(payload["crop_boxes"]),
    )


def person_boxes_from_xyxy(rows: object) -> list[PersonBox]:
    """Build PersonBox values from a list of xyxy rows."""
    if not isinstance(rows, list):
        raise ValueError("boxes must be a list of [x1, y1, x2, y2]")
    boxes: list[PersonBox] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError("each box must be [x1, y1, x2, y2]")
        boxes.append(
            PersonBox(x1=float(row[0]), y1=float(row[1]), x2=float(row[2]), y2=float(row[3]))
        )
    return boxes


def _as_person_boxes(boxes: Sequence[PersonBox] | np.ndarray) -> list[PersonBox]:
    """Accept PersonBox rows or a (T, 4) xyxy array."""
    if isinstance(boxes, np.ndarray):
        array = np.asarray(boxes, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 4:
            raise ValueError("boxes must have shape (T, 4)")
        return person_boxes_from_xyxy(array.tolist())
    return list(boxes)


def _pad_box(box: PersonBox, pad_fraction: float) -> PersonBox:
    """Expand a box by pad_fraction of its width and height on each side."""
    width = box.x2 - box.x1
    height = box.y2 - box.y1
    pad_x = pad_fraction * width
    pad_y = pad_fraction * height
    return PersonBox(
        x1=box.x1 - pad_x,
        y1=box.y1 - pad_y,
        x2=box.x2 + pad_x,
        y2=box.y2 + pad_y,
        score=box.score,
    )


def _center_size(box: PersonBox) -> tuple[float, float, float, float]:
    """Return center x, center y, width, and height."""
    width = box.x2 - box.x1
    height = box.y2 - box.y1
    return (0.5 * (box.x1 + box.x2), 0.5 * (box.y1 + box.y2), width, height)


def _ema(current: float, previous: float) -> float:
    """Blend the current value toward the previous smoothed value."""
    return SMOOTH_ALPHA * current + (1.0 - SMOOTH_ALPHA) * previous


def _box_from_center_size(cx: float, cy: float, width: float, height: float) -> PersonBox:
    """Rebuild an xyxy box from center and size."""
    half_w = 0.5 * width
    half_h = 0.5 * height
    return PersonBox(x1=cx - half_w, y1=cy - half_h, x2=cx + half_w, y2=cy + half_h)


def _expand_to_contain(crop: PersonBox, original: PersonBox) -> PersonBox:
    """Grow the crop so the original locked shooter box stays inside."""
    return PersonBox(
        x1=min(crop.x1, original.x1),
        y1=min(crop.y1, original.y1),
        x2=max(crop.x2, original.x2),
        y2=max(crop.y2, original.y2),
        score=crop.score,
    )


def _clip_to_frame(box: PersonBox, frame_width: int, frame_height: int) -> PersonBox:
    """Clip box edges to the frame rectangle."""
    return PersonBox(
        x1=min(max(box.x1, 0.0), float(frame_width)),
        y1=min(max(box.y1, 0.0), float(frame_height)),
        x2=min(max(box.x2, 0.0), float(frame_width)),
        y2=min(max(box.y2, 0.0), float(frame_height)),
        score=box.score,
    )


def _require_positive_area(box: PersonBox) -> None:
    """Reject boxes with non-positive width or height."""
    if box.x2 <= box.x1 or box.y2 <= box.y1:
        raise ValueError("crop box is degenerate")
