"""Composite card, coaching notes, quality warnings, and playback frames."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from hoop_vision.match.match import CoachingDeltas, MatchResult
from hoop_vision.pose.overlay import draw_pose_overlay
from hoop_vision.shot.phases import detect_shot_phases

UNSCORABLE_FLAGS = frozenset(
    {"frontal", "cropped", "cropped_body", "occluded", "low_confidence", "missing_joints"}
)
UNSCORABLE_WARNING = "This clip may be unscorable."
PLAYBACK_SIZE = 160
BLANK_COLOR = (24, 24, 32)
PLACEHOLDER_MATCH_CAPTION = "Match pose unavailable"
PLACEHOLDER_TEXT_COLOR = (220, 220, 220)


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
    *,
    shooting_side: str = "right",
    dtw_path: Sequence[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return user and match overlays aligned by shot phases or the DTW path."""
    user_frames = overlay_frames(user_keypoints_2d, user_scores)
    match_frames = overlay_frames(match_keypoints_2d, match_scores)
    if int(user_frames.shape[0]) <= 0 or int(match_frames.shape[0]) <= 0:
        raise ValueError("playback sequences must contain at least one frame")
    match_indexes = aligned_match_indexes(
        user_keypoints_2d,
        match_keypoints_2d,
        shooting_side=shooting_side,
        dtw_path=dtw_path,
    )
    return user_frames, match_frames[match_indexes]


def align_match_pose_to_user(
    user_keypoints_2d: np.ndarray,
    match_keypoints_2d: np.ndarray,
    match_scores: np.ndarray,
    *,
    shooting_side: str = "right",
    dtw_path: Sequence[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample match joints and scores onto the user frame timeline."""
    match_indexes = aligned_match_indexes(
        user_keypoints_2d,
        match_keypoints_2d,
        shooting_side=shooting_side,
        dtw_path=dtw_path,
    )
    joints = np.asarray(match_keypoints_2d, dtype=np.float32)[match_indexes]
    scores = np.asarray(match_scores, dtype=np.float32)[match_indexes]
    return joints, scores


def aligned_match_indexes(
    user_keypoints_2d: np.ndarray,
    match_keypoints_2d: np.ndarray,
    *,
    shooting_side: str = "right",
    dtw_path: Sequence[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Map each user frame to a match frame using phases, else DTW, else time."""
    user_count = int(np.asarray(user_keypoints_2d).shape[0])
    match_count = int(np.asarray(match_keypoints_2d).shape[0])
    if user_count <= 0 or match_count <= 0:
        raise ValueError("playback sequences must contain at least one frame")
    user_anchors = _phase_anchors(user_keypoints_2d, shooting_side)
    match_anchors = _phase_anchors(match_keypoints_2d, shooting_side)
    if user_anchors is not None and match_anchors is not None:
        return _interpolate_anchors(user_count, user_anchors, match_anchors, match_count)
    if dtw_path:
        mapped = _indexes_from_dtw(dtw_path, user_count, match_count)
        if mapped is not None:
            return mapped
    return _linear_indexes(user_count, match_count)


def placeholder_match_frames(frame_count: int) -> np.ndarray:
    """Return blank Match frames labeled as a placeholder."""
    if frame_count <= 0:
        raise ValueError("playback sequences must contain at least one frame")
    frames = np.zeros((frame_count, PLAYBACK_SIZE, PLAYBACK_SIZE, 3), dtype=np.uint8)
    frames[:] = BLANK_COLOR
    for index in range(frame_count):
        cv2.putText(
            frames[index],
            "placeholder",
            (18, PLAYBACK_SIZE // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            PLACEHOLDER_TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )
    return frames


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


def _phase_anchors(keypoints_2d: np.ndarray, shooting_side: str) -> tuple[int, ...] | None:
    try:
        phases = detect_shot_phases(keypoints_2d, shooting_side=shooting_side)
    except ValueError:
        return None
    last = int(np.asarray(keypoints_2d).shape[0]) - 1
    anchors = (0, int(phases["dip"]), int(phases["set"]), int(phases["release"]), last)
    if any(anchors[index] >= anchors[index + 1] for index in range(len(anchors) - 1)):
        return None
    return anchors


def _interpolate_anchors(
    user_count: int,
    user_anchors: tuple[int, ...],
    match_anchors: tuple[int, ...],
    match_count: int,
) -> np.ndarray:
    user_index = np.arange(user_count, dtype=np.float64)
    mapped = np.interp(user_index, np.asarray(user_anchors), np.asarray(match_anchors))
    return np.clip(np.rint(mapped), 0, match_count - 1).astype(int)


def _indexes_from_dtw(
    dtw_path: Sequence[tuple[int, int]],
    user_count: int,
    match_count: int,
) -> np.ndarray | None:
    if not dtw_path:
        return None
    user_samples = [int(pair[0]) for pair in dtw_path]
    match_samples = [int(pair[1]) for pair in dtw_path]
    last_user = max(user_samples)
    last_match = max(match_samples)
    if last_user <= 0 or last_match <= 0:
        return _linear_indexes(user_count, match_count)
    sample_to_match = np.full(last_user + 1, -1, dtype=np.int32)
    for user_sample, match_sample in zip(user_samples, match_samples, strict=True):
        sample_to_match[user_sample] = match_sample
    for index in range(1, sample_to_match.shape[0]):
        if sample_to_match[index] < 0:
            sample_to_match[index] = sample_to_match[index - 1]
    user_pos = np.linspace(0, last_user, user_count)
    match_pos = sample_to_match[np.rint(user_pos).astype(int)].astype(np.float64)
    mapped = match_pos * (match_count - 1) / last_match
    return np.clip(np.rint(mapped), 0, match_count - 1).astype(int)


def _linear_indexes(user_count: int, match_count: int) -> np.ndarray:
    if user_count == 1:
        return np.zeros(1, dtype=int)
    return np.rint(np.linspace(0, match_count - 1, user_count)).astype(int)
