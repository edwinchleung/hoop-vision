"""Detect Dip, Set Point, and Release from 2D shooting joints."""

from __future__ import annotations

import numpy as np

DIP_SEARCH_FRACTION = 0.7

_SIDE_JOINTS: dict[str, dict[str, int]] = {
    "right": {
        "wrist": 10,
        "elbow": 8,
        "shoulder": 6,
        "hip": 12,
        "knee": 14,
        "ankle": 16,
    },
    "left": {
        "wrist": 9,
        "elbow": 7,
        "shoulder": 5,
        "hip": 11,
        "knee": 13,
        "ankle": 15,
    },
}


def shooting_joints(shooting_side: str = "right") -> dict[str, int]:
    """Return COCO-17 indices for the shooting-side wrist, elbow, shoulder, hip, knee, ankle."""
    if shooting_side not in _SIDE_JOINTS:
        raise ValueError('shooting_side must be "right" or "left"')
    return dict(_SIDE_JOINTS[shooting_side])


def detect_shot_phases(
    keypoints_2d: np.ndarray,
    shooting_side: str = "right",
) -> dict[str, int]:
    """Return dip, set, and release frames from a 2D COCO-17 sequence.

    Image y grows downward, so joint height is ``-y``. Dip is the most flexed
    shooting-knee frame in the first 70% of the clip. Set is the first later
    local maximum of shooting-wrist height with the wrist above the shoulder.
    Release is the highest shooting-wrist frame at or after set.
    """
    joints = np.asarray(keypoints_2d, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[2] != 2:
        raise ValueError("keypoints_2d must have shape [T, J, 2]")
    if joints.shape[0] < 3:
        raise ValueError("phase detection needs at least 3 frames")

    side = shooting_joints(shooting_side)
    knee_angles = _knee_flexion_angles(joints, side)
    wrist_heights = -joints[:, side["wrist"], 1]
    shoulder_heights = -joints[:, side["shoulder"], 1]

    dip = _dip_frame(knee_angles)
    set_frame = _set_frame(wrist_heights, shoulder_heights, dip)
    release = _release_frame(wrist_heights, set_frame)
    if not (dip < set_frame <= release):
        raise ValueError("could not find shot phases with dip < set <= release")
    return {"dip": dip, "set": set_frame, "release": release}


def _knee_flexion_angles(joints: np.ndarray, side: dict[str, int]) -> np.ndarray:
    angles = np.empty(joints.shape[0], dtype=np.float64)
    for t in range(joints.shape[0]):
        angles[t] = joint_angle_degrees(
            joints[t, side["hip"]],
            joints[t, side["knee"]],
            joints[t, side["ankle"]],
        )
    return angles


def joint_angle_degrees(proximal: np.ndarray, vertex: np.ndarray, distal: np.ndarray) -> float:
    """Return the interior angle in degrees at ``vertex``."""
    first = np.asarray(proximal, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    second = np.asarray(distal, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denom == 0.0:
        raise ValueError("cannot measure a joint angle with a zero-length segment")
    cosine = float(np.clip(np.dot(first, second) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _dip_frame(knee_angles: np.ndarray) -> int:
    search_end = max(1, int(knee_angles.shape[0] * DIP_SEARCH_FRACTION))
    return int(np.argmin(knee_angles[:search_end]))


def _set_frame(wrist_heights: np.ndarray, shoulder_heights: np.ndarray, dip: int) -> int:
    last = wrist_heights.shape[0] - 1
    for frame in range(dip + 1, wrist_heights.shape[0]):
        if wrist_heights[frame] <= shoulder_heights[frame]:
            continue
        prev_height = wrist_heights[frame - 1]
        next_height = wrist_heights[frame + 1] if frame < last else -np.inf
        if wrist_heights[frame] >= prev_height and wrist_heights[frame] >= next_height:
            return frame
    raise ValueError("could not find shot phases with dip < set <= release")


def _release_frame(wrist_heights: np.ndarray, set_frame: int) -> int:
    return int(set_frame + np.argmax(wrist_heights[set_frame:]))
