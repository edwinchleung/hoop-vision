"""Pure visual QA metrics computed from box, track, and pose arrays."""

from __future__ import annotations

import numpy as np


def _boxes(values: np.ndarray) -> np.ndarray:
    """Return boxes as float64 with shape (T, 4)."""
    boxes = np.asarray(values, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape (T, 4)")
    return boxes


def _centers(boxes: np.ndarray) -> np.ndarray:
    """Return xy box centers with shape (T, 2)."""
    return np.stack(
        (0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3])),
        axis=1,
    )


def _frame_iou(pred: np.ndarray, label: np.ndarray) -> float:
    """Return IoU of two xyxy boxes."""
    x1 = max(pred[0], label[0])
    y1 = max(pred[1], label[1])
    x2 = min(pred[2], label[2])
    y2 = min(pred[3], label[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    pred_area = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1])
    label_area = max(0.0, label[2] - label[0]) * max(0.0, label[3] - label[1])
    union = pred_area + label_area - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def lock_iou(pred_boxes: np.ndarray, label_boxes: np.ndarray) -> float:
    """Return mean IoU between predicted and labeled shooter boxes."""
    pred = _boxes(pred_boxes)
    label = _boxes(label_boxes)
    if pred.shape != label.shape:
        raise ValueError("pred_boxes and label_boxes must have the same shape")
    if pred.shape[0] == 0:
        return 0.0
    ious = [_frame_iou(pred[t], label[t]) for t in range(pred.shape[0])]
    return float(np.mean(ious))


DEFAULT_IDENTITY_MATCH_IOU = 0.5


def identity_consistency(
    pred_boxes: np.ndarray,
    label_boxes: np.ndarray,
    *,
    match_threshold: float = DEFAULT_IDENTITY_MATCH_IOU,
) -> float:
    """Return the share of frames whose lock box IoU meets match_threshold."""
    pred = _boxes(pred_boxes)
    label = _boxes(label_boxes)
    if pred.shape != label.shape:
        raise ValueError("pred_boxes and label_boxes must have the same shape")
    if pred.shape[0] == 0:
        return 0.0
    ious = [_frame_iou(pred[t], label[t]) for t in range(pred.shape[0])]
    matched = [iou >= match_threshold for iou in ious]
    return float(np.mean(matched))


def center_error(pred_boxes: np.ndarray, label_boxes: np.ndarray) -> float:
    """Return mean Euclidean error between predicted and labeled box centers."""
    pred = _boxes(pred_boxes)
    label = _boxes(label_boxes)
    if pred.shape != label.shape:
        raise ValueError("pred_boxes and label_boxes must have the same shape")
    if pred.shape[0] == 0:
        return 0.0
    delta = _centers(pred) - _centers(label)
    return float(np.mean(np.linalg.norm(delta, axis=1)))


def id_switch_count(track_ids: np.ndarray) -> int:
    """Return how many times the shooter track ID changes between frames."""
    ids = np.asarray(track_ids).reshape(-1)
    if ids.size < 2:
        return 0
    return int(np.count_nonzero(ids[1:] != ids[:-1]))


def crop_jitter_rms(crop_boxes: np.ndarray) -> float:
    """Return RMS frame-to-frame displacement of crop centers."""
    crops = _boxes(crop_boxes)
    if crops.shape[0] < 2:
        return 0.0
    step = np.diff(_centers(crops), axis=0)
    return float(np.sqrt(np.mean(np.sum(step * step, axis=1))))


def body_in_frame_ratio(boxes: np.ndarray, frame_width: int, frame_height: int) -> float:
    """Return the share of boxes that lie fully inside the frame."""
    boxes = _boxes(boxes)
    if boxes.shape[0] == 0:
        return 0.0
    inside = (
        (boxes[:, 0] >= 0.0)
        & (boxes[:, 1] >= 0.0)
        & (boxes[:, 2] <= float(frame_width))
        & (boxes[:, 3] <= float(frame_height))
    )
    return float(np.mean(inside))


def pose_coverage(scores: np.ndarray, min_score: float = 0.3) -> float:
    """Return the share of joints whose score is at least min_score."""
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        return 0.0
    return float(np.mean(values >= min_score))


def mean_confidence(scores: np.ndarray) -> float:
    """Return the mean pose joint confidence."""
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


def max_joint_jump(keypoints: np.ndarray) -> float:
    """Return the largest consecutive-frame joint displacement in pixels."""
    joints = np.asarray(keypoints, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[2] != 2:
        raise ValueError("keypoints must have shape (T, J, 2)")
    if joints.shape[0] < 2:
        return 0.0
    step = np.linalg.norm(np.diff(joints, axis=0), axis=2)
    return float(np.max(step))


def overlay_frame_count(overlay_frames: np.ndarray) -> int:
    """Return the number of overlay frames."""
    frames = np.asarray(overlay_frames)
    if frames.size == 0:
        return 0
    if frames.ndim < 3:
        raise ValueError("overlay_frames must have shape (N, H, W[, C])")
    return int(frames.shape[0])
