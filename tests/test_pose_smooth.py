"""Savitzky-Golay smoothing of fixture pose joints."""

from __future__ import annotations

import numpy as np

from hoop_vision.pose.smooth import smooth_joints
from hoop_vision.qa.metrics import max_joint_jump

JOINT_COUNT = 17
WINDOW_LENGTH = 5


def _smooth_path(frame_count: int, coord_count: int) -> np.ndarray:
    """Return a slowly drifting joint path with shape [T, J, C]."""
    times = np.linspace(0.0, 1.0, frame_count, dtype=np.float64)
    joints = np.zeros((frame_count, JOINT_COUNT, coord_count), dtype=np.float64)
    for joint in range(JOINT_COUNT):
        joints[:, joint, 0] = 40.0 + 8.0 * times + 0.2 * joint
        joints[:, joint, 1] = 50.0 + 6.0 * times + 0.3 * joint
        if coord_count == 3:
            joints[:, joint, 2] = 0.4 * times + 0.05 * joint
    return joints


def _noisy_path(frame_count: int = 24, coord_count: int = 2) -> np.ndarray:
    """Return a smooth path plus independent per-frame joint noise."""
    rng = np.random.default_rng(0)
    clean = _smooth_path(frame_count, coord_count)
    noise = rng.normal(0.0, 4.0, size=clean.shape)
    return clean + noise


def test_noisy_sequence_has_lower_max_joint_jump_after_smoothing() -> None:
    """A noisy fixture sequence has a lower max joint jump after smoothing."""
    noisy = _noisy_path()
    smoothed = smooth_joints(noisy)

    assert max_joint_jump(smoothed) < max_joint_jump(noisy)


def test_short_sequences_are_unchanged() -> None:
    """Sequences shorter than the default window are returned unchanged."""
    short = _noisy_path(frame_count=WINDOW_LENGTH - 1)
    smoothed = smooth_joints(short)

    np.testing.assert_array_equal(smoothed, short)


def test_output_shape_stays_t_j_c() -> None:
    """Smoothing keeps 2D and 3D joint arrays at shape [T, J, C]."""
    joints_2d = _noisy_path(coord_count=2)
    joints_3d = _noisy_path(coord_count=3)

    smoothed_2d = smooth_joints(joints_2d)
    smoothed_3d = smooth_joints(joints_3d)

    assert smoothed_2d.shape == joints_2d.shape
    assert smoothed_3d.shape == joints_3d.shape
    assert smoothed_2d.shape[1] == JOINT_COUNT
    assert smoothed_2d.shape[2] == 2
    assert smoothed_3d.shape[2] == 3
