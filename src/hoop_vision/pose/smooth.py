"""Savitzky-Golay smoothing for per-joint pose coordinates."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

DEFAULT_WINDOW_LENGTH = 5
DEFAULT_POLYORDER = 2


def smooth_joints(
    keypoints: np.ndarray,
    window_length: int = DEFAULT_WINDOW_LENGTH,
    polyorder: int = DEFAULT_POLYORDER,
) -> np.ndarray:
    """Smooth each joint coordinate independently with Savitzky-Golay."""
    joints = np.asarray(keypoints, dtype=np.float64)
    if joints.ndim != 3:
        raise ValueError("keypoints must have shape [T, J, C]")
    if window_length < 1 or window_length % 2 == 0:
        raise ValueError("window_length must be a positive odd integer")
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError("polyorder must be non-negative and less than window_length")
    if joints.shape[0] < window_length:
        return joints.copy()

    smoothed = np.empty_like(joints)
    for joint in range(joints.shape[1]):
        for coord in range(joints.shape[2]):
            smoothed[:, joint, coord] = savgol_filter(
                joints[:, joint, coord],
                window_length=window_length,
                polyorder=polyorder,
            )
    return smoothed
