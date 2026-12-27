"""Draw a COCO-17 skeleton overlay and write overlay video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

COCO17_EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)
JOINT_COLOR = (40, 180, 255)
BONE_COLOR = (80, 220, 120)
DEFAULT_MIN_SCORE = 0.3


def draw_pose_overlay(
    frame: np.ndarray,
    keypoints_2d: np.ndarray,
    scores: np.ndarray | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
) -> np.ndarray:
    """Return a copy of frame with the COCO-17 skeleton drawn on it."""
    canvas = np.array(frame, copy=True)
    joints = np.asarray(keypoints_2d, dtype=np.float64)
    if joints.ndim == 3:
        joints = joints[0]
    if joints.ndim != 2 or joints.shape[1] != 2:
        raise ValueError("keypoints_2d must have shape [J, 2] or [1, J, 2]")
    score_row = None if scores is None else np.asarray(scores, dtype=np.float64).reshape(-1)

    def visible(index: int) -> bool:
        return score_row is None or float(score_row[index]) >= min_score

    for start, end in COCO17_EDGES:
        if start >= len(joints) or end >= len(joints):
            continue
        if not (visible(start) and visible(end)):
            continue
        cv2.line(canvas, _pixel(joints[start]), _pixel(joints[end]), BONE_COLOR, 2)
    for index, joint in enumerate(joints):
        if visible(index):
            cv2.circle(canvas, _pixel(joint), 2, JOINT_COLOR, -1)
    return canvas


def write_overlay_video(frames: np.ndarray, path: Path, fps: float) -> Path:
    """Write overlay frames to a video file and return the path."""
    stack = np.asarray(frames)
    if stack.ndim != 4 or stack.shape[-1] != 3:
        raise ValueError("frames must have shape [N, H, W, 3]")
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    height, width = int(stack.shape[1]), int(stack.shape[2])
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open overlay video: {output}")
    for frame in stack:
        writer.write(np.asarray(frame, dtype=np.uint8))
    writer.release()
    return output


def _pixel(joint: np.ndarray) -> tuple[int, int]:
    """Round a 2D joint to integer pixel coordinates."""
    return (int(round(float(joint[0]))), int(round(float(joint[1]))))
