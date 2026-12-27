"""Skeleton overlay drawing on blank numpy frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hoop_vision.pose.overlay import draw_pose_overlay, write_overlay_video

JOINT_COUNT = 17


def _standing_pose() -> tuple[np.ndarray, np.ndarray]:
    """Return one COCO-17 skeleton and high joint scores."""
    keypoints = np.zeros((JOINT_COUNT, 2), dtype=np.float64)
    keypoints[0] = (32.0, 10.0)
    keypoints[1] = (30.0, 8.0)
    keypoints[2] = (34.0, 8.0)
    keypoints[3] = (28.0, 10.0)
    keypoints[4] = (36.0, 10.0)
    keypoints[5] = (24.0, 20.0)
    keypoints[6] = (40.0, 20.0)
    keypoints[7] = (20.0, 32.0)
    keypoints[8] = (44.0, 32.0)
    keypoints[9] = (18.0, 44.0)
    keypoints[10] = (46.0, 44.0)
    keypoints[11] = (26.0, 40.0)
    keypoints[12] = (38.0, 40.0)
    keypoints[13] = (26.0, 52.0)
    keypoints[14] = (38.0, 52.0)
    keypoints[15] = (26.0, 62.0)
    keypoints[16] = (38.0, 62.0)
    scores = np.full(JOINT_COUNT, 0.95, dtype=np.float64)
    return keypoints, scores


def test_overlay_draws_skeleton_on_blank_frame() -> None:
    """Drawing a COCO-17 skeleton changes pixels on a blank numpy frame."""
    frame = np.zeros((72, 64, 3), dtype=np.uint8)
    keypoints, scores = _standing_pose()

    overlay = draw_pose_overlay(frame, keypoints, scores)

    assert overlay.shape == frame.shape
    assert overlay.dtype == np.uint8
    assert not np.array_equal(overlay, frame)
    np.testing.assert_array_equal(frame, np.zeros_like(frame))


def test_write_overlay_video_creates_file(tmp_path: Path) -> None:
    """Overlay frames can be written to a video file without a pose model."""
    frame = np.zeros((72, 64, 3), dtype=np.uint8)
    keypoints, scores = _standing_pose()
    drawn = draw_pose_overlay(frame, keypoints, scores)
    frames = np.stack([drawn, drawn], axis=0)
    path = tmp_path / "overlay.mp4"

    written = write_overlay_video(frames, path, fps=10.0)

    assert written == path
    assert path.is_file()
    assert path.stat().st_size > 0
