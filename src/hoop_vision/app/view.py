"""Composite card, coaching notes, quality warnings, and playback frames."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from hoop_vision.match.match import CoachingDeltas, MatchResult
from hoop_vision.pose.overlay import draw_pose_overlay

UNSCORABLE_FLAGS = frozenset(
    {"frontal", "cropped", "cropped_body", "occluded", "low_confidence", "missing_joints"}
)
UNSCORABLE_WARNING = "This clip may be unscorable."
PLAYBACK_SIZE = 160
BLANK_COLOR = (24, 24, 32)


@dataclass(frozen=True, slots=True)
class CompositeCard:
    """Base and Upper match labels for the result card."""

    base_player_id: str
    upper_player_id: str
    base_label: str
    upper_label: str


def composite_card(match: MatchResult) -> CompositeCard:
    """Return Base and Upper player labels for the composite card."""
    return CompositeCard(
        base_player_id=match.base_player_id,
        upper_player_id=match.upper_player_id,
        base_label=f"Base: {match.base_player_id}",
        upper_label=f"Upper: {match.upper_player_id}",
    )


def coaching_notes(match: MatchResult) -> tuple[str, ...]:
    """Return coaching strings from a match result."""
    return match.deltas.coaching


def quality_warning(
    quality_flags: Sequence[str],
    labels: Mapping[str, str] | None = None,
) -> str | None:
    """Return an unscorable warning when the clip is frontal, cropped, or occluded."""
    flags = {str(flag) for flag in quality_flags}
    camera_view = "" if labels is None else str(labels.get("camera_view", ""))
    if camera_view == "frontal" or flags & UNSCORABLE_FLAGS:
        return UNSCORABLE_WARNING
    return None


def fixture_match_result() -> MatchResult:
    """Return the deterministic Curry Base and Booker Upper fixture match."""
    return MatchResult(
        base_player_id="curry",
        upper_player_id="booker",
        base_distance=0.12,
        upper_distance=0.18,
        base_dtw_path=((0, 0), (31, 31)),
        upper_dtw_path=((0, 0), (31, 31)),
        deltas=CoachingDeltas(
            hip_drop=0.01,
            stance_width=0.01,
            knee_flexion_mean=1.0,
            elbow_flare=0.01,
            set_point_height=-0.02,
            release_angle=1.0,
            wrist_path_mean=0.01,
            coaching=(
                "knee bend is shallower than curry",
                "hip drop is larger than curry",
                "stance is wider than curry",
                "elbow flare is larger than booker",
                "set point is lower than booker",
                "release angle is larger than booker",
                "wrist path is higher than booker",
            ),
        ),
    )


def dual_playback_frames(
    user_keypoints_2d: np.ndarray,
    user_scores: np.ndarray,
    match_keypoints_2d: np.ndarray,
    match_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return synced user and match skeleton overlay frame sequences."""
    user_frames = overlay_frames(user_keypoints_2d, user_scores)
    match_frames = overlay_frames(match_keypoints_2d, match_scores)
    frame_count = min(int(user_frames.shape[0]), int(match_frames.shape[0]))
    if frame_count <= 0:
        raise ValueError("playback sequences must contain at least one frame")
    return user_frames[:frame_count], match_frames[:frame_count]


def overlay_frames(keypoints_2d: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Draw a COCO-17 skeleton on a blank canvas for each frame."""
    joints = np.asarray(keypoints_2d, dtype=np.float64)
    score_arr = np.asarray(scores, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[2] != 2:
        raise ValueError("keypoints_2d must have shape [T, J, 2]")
    if score_arr.shape != joints.shape[:2]:
        raise ValueError("scores must have shape [T, J]")
    fitted = _fit_keypoints_to_canvas(joints)
    frames = np.zeros((fitted.shape[0], PLAYBACK_SIZE, PLAYBACK_SIZE, 3), dtype=np.uint8)
    frames[:] = BLANK_COLOR
    for index in range(fitted.shape[0]):
        frames[index] = draw_pose_overlay(frames[index], fitted[index], score_arr[index])
    return frames


def _fit_keypoints_to_canvas(keypoints_2d: np.ndarray) -> np.ndarray:
    """Scale joints into the playback canvas when they fall outside it."""
    joints = np.asarray(keypoints_2d, dtype=np.float64)
    if joints.size == 0:
        return joints
    max_x = float(np.nanmax(joints[:, :, 0]))
    max_y = float(np.nanmax(joints[:, :, 1]))
    min_x = float(np.nanmin(joints[:, :, 0]))
    min_y = float(np.nanmin(joints[:, :, 1]))
    if min_x >= 0.0 and min_y >= 0.0 and max_x < PLAYBACK_SIZE and max_y < PLAYBACK_SIZE:
        return joints
    margin = 8.0
    span = max(max_x - min_x, max_y - min_y, 1.0)
    scale = (PLAYBACK_SIZE - 2.0 * margin) / span
    fitted = joints.copy()
    fitted[:, :, 0] = (joints[:, :, 0] - min_x) * scale + margin
    fitted[:, :, 1] = (joints[:, :, 1] - min_y) * scale + margin
    return fitted
