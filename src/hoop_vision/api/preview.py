"""JPEG previews from uploaded video bytes or stored pose keypoints."""

from __future__ import annotations

import tempfile
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from hoop_vision.app.view import overlay_frames
from hoop_vision.data.schema import ShotRecord
from hoop_vision.pose.extract import iter_video_frames


def jpeg_from_video_bytes(
    video_bytes: bytes,
    *,
    filename: str = "clip.mp4",
    frame_index: int = 0,
) -> tuple[bytes, int, float]:
    """Return a JPEG for one decoded frame, the clip frame count, and fps."""
    if not video_bytes:
        raise ValueError("upload is empty")
    if frame_index < 0:
        raise ValueError("frame_index must be a non-negative integer")
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(video_bytes)
        temp_path = Path(handle.name)
    try:
        frame_iter, fps = iter_video_frames(temp_path)
        selected: np.ndarray | None = None
        frame_count = 0
        with closing(frame_iter):
            for index, frame in enumerate(frame_iter):
                if index == frame_index:
                    selected = frame.copy()
                frame_count += 1
        if selected is None or frame_index >= frame_count:
            raise ValueError(
                f"frame_index {frame_index} is out of range (clip has {frame_count} frames)"
            )
        return _encode_jpeg_bgr(selected), frame_count, float(fps)
    except (FileNotFoundError, ValueError) as exc:
        if "frame_index" in str(exc):
            raise
        raise ValueError("video is unreadable") from exc
    finally:
        temp_path.unlink(missing_ok=True)


def jpeg_from_shot_record(record: ShotRecord) -> bytes:
    """Return a JPEG preview from stored pose keypoints when no source video exists."""
    joints = (
        record.keypoints_2d_smooth
        if record.keypoints_2d_smooth is not None
        else record.keypoints_2d
    )
    overlay = overlay_frames(joints, record.scores)
    if overlay.shape[0] <= 0:
        raise ValueError("shot has no frames")
    return _encode_jpeg_bgr(overlay[0])


def _encode_jpeg_bgr(frame_bgr: np.ndarray) -> bytes:
    """Encode a BGR image as JPEG bytes."""
    success, encoded = cv2.imencode(".jpg", frame_bgr)
    if not success:
        raise ValueError("failed to encode preview jpeg")
    return encoded.tobytes()
