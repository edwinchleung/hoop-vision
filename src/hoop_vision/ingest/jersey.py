"""Local jersey-number detection on upper-body crops."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.ingest.crop import _clip_to_frame
from hoop_vision.ingest.detect import _predict_boxes, resolve_model_root
from hoop_vision.ingest.phone import PersonBox

JERSEY_WEIGHTS_PT = "jersey-number.pt"
JERSEY_WEIGHTS_ONNX = "jersey-number.onnx"
JERSEY_TOP_FRACTION = 0.20
JERSEY_BOTTOM_FRACTION = 0.55
JERSEY_SIDE_INSET_FRACTION = 0.10


@dataclass(slots=True)
class JerseyReader:
    """Loaded local jersey-number detector."""

    weights_path: Path
    model: object


def resolve_jersey_weights(model_root: str | Path | None = None) -> Path:
    """Return the jersey weights path, preferring ``.pt`` over ``.onnx`` when both exist."""
    root = resolve_model_root(model_root)
    pt_path = root / JERSEY_WEIGHTS_PT
    onnx_path = root / JERSEY_WEIGHTS_ONNX
    if pt_path.is_file():
        return pt_path
    if onnx_path.is_file():
        return onnx_path
    raise FileNotFoundError(f"missing jersey model weights: {pt_path}")


def load_jersey_reader(model_root: str | Path | None = None) -> JerseyReader:
    """Load the jersey-number model from the local model root only."""
    weights_path = resolve_jersey_weights(model_root)
    return JerseyReader(weights_path=weights_path, model=_load_jersey_model(weights_path))


def crop_jersey_region(frame_bgr: np.ndarray, box: PersonBox) -> np.ndarray:
    """Crop the upper-body jersey region for one person box, clipped to the frame."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must be HxWx3 BGR")
    frame_height, frame_width = frame_bgr.shape[:2]
    clipped = _clip_to_frame(box, frame_width, frame_height)
    box_h = clipped.y2 - clipped.y1
    box_w = clipped.x2 - clipped.x1
    if box_h <= 0.0 or box_w <= 0.0:
        raise ValueError("person box has non-positive area after clipping")

    y1 = clipped.y1 + JERSEY_TOP_FRACTION * box_h
    y2 = clipped.y1 + JERSEY_BOTTOM_FRACTION * box_h
    x1 = clipped.x1 + JERSEY_SIDE_INSET_FRACTION * box_w
    x2 = clipped.x2 - JERSEY_SIDE_INSET_FRACTION * box_w

    ix1 = int(min(max(x1, 0.0), float(frame_width)))
    iy1 = int(min(max(y1, 0.0), float(frame_height)))
    ix2 = int(min(max(x2, 0.0), float(frame_width)))
    iy2 = int(min(max(y2, 0.0), float(frame_height)))
    if ix2 <= ix1 or iy2 <= iy1:
        raise ValueError("jersey crop is degenerate after clipping")
    return frame_bgr[iy1:iy2, ix1:ix2].copy()


def read_jersey_crop(reader: JerseyReader, crop_bgr: np.ndarray) -> tuple[int | None, float]:
    """Run the jersey model on a BGR crop and return number (0–99) and confidence."""
    best_number: int | None = None
    best_conf = 0.0
    for _row, score, class_name in _predict_boxes(reader.model, crop_bgr):
        number = _parse_jersey_class(class_name)
        if number is None:
            continue
        if score > best_conf:
            best_number = number
            best_conf = score
    return best_number, best_conf


def read_jersey_number(
    reader: JerseyReader,
    frame_bgr: np.ndarray,
    box: PersonBox,
) -> tuple[int | None, float]:
    """Crop the jersey region from a frame and read the visible number."""
    crop = crop_jersey_region(frame_bgr, box)
    return read_jersey_crop(reader, crop)


def try_load_jersey_reader(model_root: str | Path | None = None) -> JerseyReader | None:
    """Load the local jersey model when weights exist; return None when they do not."""
    try:
        resolve_jersey_weights(model_root)
    except FileNotFoundError:
        return None
    return load_jersey_reader(model_root)


def _load_jersey_model(weights: Path) -> object:
    from ultralytics import YOLO

    return YOLO(str(weights.resolve()))


def _parse_jersey_class(class_name: str) -> int | None:
    """Map a YOLO class label to a jersey integer 0–99."""
    text = class_name.strip()
    if not text.isdigit():
        return None
    value = int(text)
    if 0 <= value <= 99:
        return value
    return None
