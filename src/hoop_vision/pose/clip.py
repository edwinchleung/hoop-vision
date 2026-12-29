"""Shared clip lock, pose extraction, smoothing, and quality flags."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hoop_vision.ingest.clip_lock import ShooterLockSnapshot, lock_clip
from hoop_vision.ingest.detect import BasketballDetector
from hoop_vision.ingest.frames import close_frame_iterator
from hoop_vision.pose.extract import (
    estimate_crop_pose,
    extract_pose_in_roi,
    iter_video_frames,
    load_rtmw3d,
    pose_quality_flags,
    probe_video,
)
from hoop_vision.pose.smooth import smooth_joints
from hoop_vision.qa.metrics import pose_coverage
from hoop_vision.qa.thresholds import DEFAULT_THRESHOLDS


def extract_clip_pose(
    video_path: Path,
    source_type: str,
    *,
    click_xy: tuple[float, float] | None = None,
    click_frame: int = 0,
    jersey_number: int | None = None,
    team_color: str | None = None,
    detector: BasketballDetector | None = None,
    pose_model: object | None = None,
) -> tuple[dict[str, np.ndarray], float, tuple[str, ...], ShooterLockSnapshot | None]:
    """Lock the shooter, extract RTMW3D pose, smooth joints, and score quality."""
    frame_count, fps = probe_video(video_path)
    size_frames, _size_fps = iter_video_frames(video_path)
    try:
        first = next(size_frames)
        height, width = first.shape[:2]
    finally:
        close_frame_iterator(size_frames)
    lock = lock_clip(
        video_path,
        source_type,
        width,
        height,
        click_xy=click_xy,
        click_frame=click_frame,
        jersey_number=jersey_number,
        team_color=team_color,
        detector=detector,
    )
    crop_boxes = lock.crop_boxes
    if len(crop_boxes) != frame_count:
        raise ValueError("video frame count must match crop boxes")
    model = pose_model if pose_model is not None else load_rtmw3d()

    def estimator(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return estimate_crop_pose(model, crop_bgr)

    pose_frames, _pose_fps = iter_video_frames(video_path)
    try:
        keypoints_3d, keypoints_2d, scores = extract_pose_in_roi(
            pose_frames,
            crop_boxes,
            estimator,
        )
    finally:
        close_frame_iterator(pose_frames)
    timestamps = np.arange(frame_count, dtype=np.float32) / float(fps)
    flags = list(pose_quality_flags(scores, crop_boxes, width, height))
    coverage = pose_coverage(scores, DEFAULT_THRESHOLDS.min_joint_score)
    if coverage < DEFAULT_THRESHOLDS.min_pose_coverage:
        flags.append("occluded")
    pose = {
        "keypoints_3d": np.asarray(keypoints_3d, dtype=np.float32),
        "keypoints_2d": np.asarray(keypoints_2d, dtype=np.float32),
        "scores": np.asarray(scores, dtype=np.float32),
        "timestamps": timestamps,
        "keypoints_3d_smooth": smooth_joints(keypoints_3d),
        "keypoints_2d_smooth": smooth_joints(keypoints_2d),
    }
    return pose, float(fps), tuple(flags), lock.snapshot
