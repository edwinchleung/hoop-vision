"""Pose playback array helpers for stored shot records."""

from __future__ import annotations

import numpy as np

from hoop_vision.data.schema import ShotRecord


def pose_playback_arrays(record: ShotRecord) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 2d keypoints, scores, and timestamps, preferring smoothed 2d when stored."""
    joints = (
        record.keypoints_2d_smooth
        if record.keypoints_2d_smooth is not None
        else record.keypoints_2d
    )
    return joints, record.scores, record.timestamps
