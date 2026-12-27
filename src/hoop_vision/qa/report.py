"""Write QA report.json and a contact-sheet PNG of sampled overlay frames."""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CONTACT_SHEET_NAME = "contact_sheet.png"
REPORT_NAME = "report.json"
MAX_SHEET_FRAMES = 8
BOX_COLOR = np.array([80, 220, 120], dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class QaReport:
    """PASS/FAIL verdict and metric values for one visual QA run."""

    run_id: str
    passed: bool
    metrics: dict[str, float]
    thresholds: dict[str, float | int]
    failures: list[str]


def write_report(report: QaReport, run_dir: Path) -> Path:
    """Write report.json for one QA run and return its path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / REPORT_NAME
    payload = {
        "run_id": report.run_id,
        "passed": report.passed,
        "metrics": report.metrics,
        "thresholds": report.thresholds,
        "failures": report.failures,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def write_contact_sheet(
    overlay_frames: np.ndarray,
    pred_boxes: np.ndarray,
    run_dir: Path,
) -> Path:
    """Write a contact sheet of sampled overlay frames with predicted boxes."""
    run_dir.mkdir(parents=True, exist_ok=True)
    sheet = _build_contact_sheet(overlay_frames, pred_boxes)
    path = run_dir / CONTACT_SHEET_NAME
    _write_png_rgb(path, sheet)
    return path


def _sample_indices(frame_count: int) -> np.ndarray:
    """Return evenly spaced frame indices, capped at MAX_SHEET_FRAMES."""
    if frame_count <= 0:
        return np.zeros(0, dtype=np.int32)
    count = min(frame_count, MAX_SHEET_FRAMES)
    if count == 1:
        return np.array([0], dtype=np.int32)
    return np.linspace(0, frame_count - 1, count, dtype=np.int32)


def _as_rgb(frame: np.ndarray) -> np.ndarray:
    """Return a uint8 RGB copy of one overlay frame."""
    image = np.asarray(frame)
    if image.ndim == 2:
        image = np.stack((image, image, image), axis=2)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("overlay frames must be HxW or HxWxC")
    rgb = np.clip(image[:, :, :3], 0, 255).astype(np.uint8)
    return np.array(rgb, copy=True)


def _draw_box(frame: np.ndarray, box: np.ndarray) -> None:
    """Draw an xyxy rectangle on an RGB frame in place."""
    height, width = frame.shape[:2]
    x1 = int(np.clip(round(float(box[0])), 0, width - 1))
    y1 = int(np.clip(round(float(box[1])), 0, height - 1))
    x2 = int(np.clip(round(float(box[2])), 0, width - 1))
    y2 = int(np.clip(round(float(box[3])), 0, height - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    frame[y1, x1 : x2 + 1] = BOX_COLOR
    frame[y2, x1 : x2 + 1] = BOX_COLOR
    frame[y1 : y2 + 1, x1] = BOX_COLOR
    frame[y1 : y2 + 1, x2] = BOX_COLOR


def _build_contact_sheet(overlay_frames: np.ndarray, pred_boxes: np.ndarray) -> np.ndarray:
    """Tile sampled overlay frames into one RGB contact sheet."""
    frames = np.asarray(overlay_frames)
    boxes = np.asarray(pred_boxes, dtype=np.float64)
    if frames.shape[0] == 0:
        return np.zeros((16, 16, 3), dtype=np.uint8)
    indices = _sample_indices(int(frames.shape[0]))
    tiles: list[np.ndarray] = []
    for index in indices:
        tile = _as_rgb(frames[int(index)])
        if boxes.ndim == 2 and int(index) < boxes.shape[0]:
            _draw_box(tile, boxes[int(index)])
        tiles.append(tile)
    tile_h = max(tile.shape[0] for tile in tiles)
    tile_w = max(tile.shape[1] for tile in tiles)
    sheet = np.zeros((tile_h, tile_w * len(tiles), 3), dtype=np.uint8)
    for col, tile in enumerate(tiles):
        sheet[: tile.shape[0], col * tile_w : col * tile_w + tile.shape[1]] = tile
    return sheet


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    """Return one length-prefixed PNG chunk."""
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    """Write an RGB uint8 array as a PNG file."""
    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("contact sheet must have shape (H, W, 3)")
    height, width = image.shape[:2]
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)
