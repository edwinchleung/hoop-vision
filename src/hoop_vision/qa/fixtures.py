"""Built-in synthetic runs for QA tests and the CLI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME_COUNT = 8
FRAME_WIDTH = 128
FRAME_HEIGHT = 128
JOINT_COUNT = 17


@dataclass(frozen=True, slots=True)
class SyntheticRun:
    """Labeled boxes, tracks, crops, pose, and overlay frames for one QA run."""

    run_id: str
    pred_boxes: np.ndarray
    label_boxes: np.ndarray
    track_ids: np.ndarray
    crop_boxes: np.ndarray
    keypoints: np.ndarray
    scores: np.ndarray
    overlay_frames: np.ndarray
    frame_width: int
    frame_height: int


def _blank_overlays(count: int = FRAME_COUNT) -> np.ndarray:
    """Return dark RGB overlay frames."""
    frames = np.zeros((count, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    frames[:] = (24, 24, 32)
    return frames


def _stable_boxes() -> np.ndarray:
    """Return a slowly drifting shooter box in xyxy pixels."""
    boxes = np.zeros((FRAME_COUNT, 4), dtype=np.float64)
    for t in range(FRAME_COUNT):
        x1 = 36.0 + 0.5 * t
        y1 = 16.0 + 0.25 * t
        boxes[t] = (x1, y1, x1 + 52.0, y1 + 96.0)
    return boxes


def _pose_inside_boxes(boxes: np.ndarray, step: float) -> np.ndarray:
    """Place 17 joints inside each box with a small per-frame step."""
    keypoints = np.zeros((FRAME_COUNT, JOINT_COUNT, 2), dtype=np.float64)
    for t in range(FRAME_COUNT):
        x1, y1, x2, y2 = boxes[t]
        cx = 0.5 * (x1 + x2)
        for joint in range(JOINT_COUNT):
            keypoints[t, joint, 0] = cx + (joint % 5) - 2.0 + step * t
            keypoints[t, joint, 1] = y1 + 8.0 + joint * 4.0 + step * t
            keypoints[t, joint, 0] = min(max(keypoints[t, joint, 0], x1 + 2.0), x2 - 2.0)
            keypoints[t, joint, 1] = min(max(keypoints[t, joint, 1], y1 + 2.0), y2 - 2.0)
    return keypoints


def good_run() -> SyntheticRun:
    """Stable lock, one track ID, full body, high-confidence pose."""
    labels = _stable_boxes()
    preds = labels.copy()
    crops = labels.copy()
    crops[:, [0, 2]] += 0.4
    return SyntheticRun(
        run_id="qa-good",
        pred_boxes=preds,
        label_boxes=labels,
        track_ids=np.ones(FRAME_COUNT, dtype=np.int32),
        crop_boxes=crops,
        keypoints=_pose_inside_boxes(labels, step=0.4),
        scores=np.full((FRAME_COUNT, JOINT_COUNT), 0.92, dtype=np.float64),
        overlay_frames=_blank_overlays(),
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
    )


def bad_run() -> SyntheticRun:
    """Teleporting box, ID switch, and a huge joint jump."""
    labels = _stable_boxes()
    preds = labels.copy()
    preds[4:] = np.array([80.0, 4.0, 124.0, 60.0])
    track_ids = np.ones(FRAME_COUNT, dtype=np.int32)
    track_ids[4:] = 2
    crops = preds.copy()
    crops[1::2, [0, 2]] += 18.0
    keypoints = _pose_inside_boxes(labels, step=0.4)
    keypoints[5:, :, 0] += 70.0
    scores = np.full((FRAME_COUNT, JOINT_COUNT), 0.92, dtype=np.float64)
    scores[4:] = 0.15
    return SyntheticRun(
        run_id="qa-bad",
        pred_boxes=preds,
        label_boxes=labels,
        track_ids=track_ids,
        crop_boxes=crops,
        keypoints=keypoints,
        scores=scores,
        overlay_frames=_blank_overlays(),
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
    )
