"""Dip, set, and release detection on fixture skeletons."""

from __future__ import annotations

import numpy as np
import pytest

from hoop_vision.shot.phases import detect_shot_phases

JOINT_COUNT = 17
FRAME_COUNT = 20
DIP_FRAME = 4
SET_FRAME = 10
RELEASE_FRAME = 14

# COCO-17: left then right for each pair.
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16


def jumpshot_keypoints_2d(
    frame_count: int = FRAME_COUNT,
    dip: int = DIP_FRAME,
    set_frame: int = SET_FRAME,
    release: int = RELEASE_FRAME,
    shooting_side: str = "right",
) -> np.ndarray:
    """Return a COCO-17 jump-shot clip with known dip, set, and release frames."""
    joints = np.zeros((frame_count, JOINT_COUNT, 2), dtype=np.float64)
    shoulder_y = 50.0
    wrist_y = _wrist_y_series(frame_count, dip, set_frame, release)
    knee_flex = _knee_flex_series(frame_count, dip)

    for t in range(frame_count):
        joints[t] = _standing_pose()
        flex = float(knee_flex[t])
        hip_drop = 12.0 * flex
        joints[t, RIGHT_HIP, 1] = 100.0 + hip_drop
        joints[t, LEFT_HIP, 1] = 100.0 + hip_drop
        joints[t, RIGHT_KNEE, 0] = 72.0 + 22.0 * flex
        joints[t, LEFT_KNEE, 0] = 48.0 - 22.0 * flex
        joints[t, RIGHT_WRIST, 1] = float(wrist_y[t])
        joints[t, RIGHT_ELBOW, 1] = 0.5 * (shoulder_y + float(wrist_y[t]))
        joints[t, LEFT_WRIST, 1] = 100.0
        if shooting_side == "left":
            joints[t, :, 0] = 120.0 - joints[t, :, 0]
            joints[t, LEFT_WRIST, 1] = float(wrist_y[t])
            joints[t, LEFT_ELBOW, 1] = 0.5 * (shoulder_y + float(wrist_y[t]))
            joints[t, RIGHT_WRIST, 1] = 100.0
    return joints


def _standing_pose() -> np.ndarray:
    pose = np.zeros((JOINT_COUNT, 2), dtype=np.float64)
    pose[0] = (60.0, 20.0)
    pose[1] = (55.0, 18.0)
    pose[2] = (65.0, 18.0)
    pose[3] = (50.0, 20.0)
    pose[4] = (70.0, 20.0)
    pose[LEFT_SHOULDER] = (40.0, 50.0)
    pose[RIGHT_SHOULDER] = (80.0, 50.0)
    pose[LEFT_ELBOW] = (35.0, 80.0)
    pose[RIGHT_ELBOW] = (85.0, 80.0)
    pose[LEFT_WRIST] = (35.0, 100.0)
    pose[RIGHT_WRIST] = (90.0, 95.0)
    pose[LEFT_HIP] = (48.0, 100.0)
    pose[RIGHT_HIP] = (72.0, 100.0)
    pose[LEFT_KNEE] = (48.0, 140.0)
    pose[RIGHT_KNEE] = (72.0, 140.0)
    pose[LEFT_ANKLE] = (40.0, 180.0)
    pose[RIGHT_ANKLE] = (80.0, 180.0)
    return pose


def _wrist_y_series(frame_count: int, dip: int, set_frame: int, release: int) -> np.ndarray:
    """Image y for the shooting wrist: dip low, set local peak, release highest."""
    ys = np.zeros(frame_count, dtype=np.float64)
    for t in range(frame_count):
        if t <= dip:
            ys[t] = 95.0 - 2.0 * t
        elif t <= set_frame:
            span = max(set_frame - dip, 1)
            ys[t] = 85.0 - 50.0 * (t - dip) / span
        elif t <= set_frame + 2:
            ys[t] = 40.0
        elif t <= release:
            span = max(release - (set_frame + 2), 1)
            ys[t] = 40.0 - 22.0 * (t - (set_frame + 2)) / span
        else:
            ys[t] = 18.0 + 6.0 * (t - release)
    ys[set_frame] = 35.0
    ys[release] = 18.0
    if set_frame + 1 < frame_count:
        ys[set_frame + 1] = 40.0
    return ys


def _knee_flex_series(frame_count: int, dip: int) -> np.ndarray:
    flex = np.zeros(frame_count, dtype=np.float64)
    for t in range(frame_count):
        if t <= dip:
            flex[t] = t / max(dip, 1)
        else:
            flex[t] = max(0.0, 1.0 - (t - dip) / 6.0)
    flex[dip] = 1.0
    return flex


def test_fixture_phases_match_known_dip_set_release() -> None:
    """A 20-frame fixture with known peaks reports dip=4, set=10, release=14."""
    phases = detect_shot_phases(jumpshot_keypoints_2d())

    assert phases == {"dip": DIP_FRAME, "set": SET_FRAME, "release": RELEASE_FRAME}
    assert phases["dip"] < phases["set"] <= phases["release"]


def test_left_side_uses_left_wrist_and_knee() -> None:
    """shooting_side='left' reads the left-side joints."""
    phases = detect_shot_phases(
        jumpshot_keypoints_2d(shooting_side="left"),
        shooting_side="left",
    )

    assert phases == {"dip": DIP_FRAME, "set": SET_FRAME, "release": RELEASE_FRAME}


def test_missing_phase_order_raises() -> None:
    """A clip with no wrist rise above the shoulder cannot form dip < set <= release."""
    standing = np.stack([_standing_pose() for _ in range(FRAME_COUNT)])

    with pytest.raises(ValueError, match="phase"):
        detect_shot_phases(standing)
