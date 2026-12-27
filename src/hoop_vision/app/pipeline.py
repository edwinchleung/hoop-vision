"""Process a Jumpshot Creator upload and catalog the shot."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.app.view import dual_playback_frames, fixture_match_result
from hoop_vision.data.records import save_shot
from hoop_vision.data.schema import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_PROCESSED_ROOT,
    ShotFeatures,
    ShotRecord,
)
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.match.library import load_library
from hoop_vision.match.match import MatchResult, match_shot
from hoop_vision.pose.extract import (
    estimate_crop_pose,
    extract_pose_in_roi,
    load_rtmw3d,
    pose_quality_flags,
    read_video_frames,
)
from hoop_vision.pose.smooth import smooth_joints
from hoop_vision.shot.features import analyze_shot, write_shot_features

FIXTURE_FRAME_COUNT = 8
FIXTURE_FPS = 30.0
JOINT_COUNT = 17
FIXTURE_QUALITY_FLAGS = ("cropped_body",)


@dataclass(frozen=True, slots=True)
class UploadResult:
    """Cataloged upload plus match, warning flags, and playback frames."""

    record: ShotRecord
    match: MatchResult
    user_frames: np.ndarray
    match_frames: np.ndarray
    quality_flags: tuple[str, ...]
    labels: dict[str, str]


def fixture_mode() -> bool:
    """Return True when HOOP_UI_FIXTURE is set to 1."""
    return os.environ.get("HOOP_UI_FIXTURE", "").strip() == "1"


def fixture_pose_arrays() -> dict[str, np.ndarray]:
    """Return deterministic COCO-17 pose arrays for CPU fixture runs."""
    timestamps = np.arange(FIXTURE_FRAME_COUNT, dtype=np.float32) / FIXTURE_FPS
    keypoints_2d = np.zeros((FIXTURE_FRAME_COUNT, JOINT_COUNT, 2), dtype=np.float32)
    keypoints_3d = np.zeros((FIXTURE_FRAME_COUNT, JOINT_COUNT, 3), dtype=np.float32)
    scores = np.full((FIXTURE_FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32)
    for frame in range(FIXTURE_FRAME_COUNT):
        pose = _standing_pose(frame)
        keypoints_2d[frame] = pose
        keypoints_3d[frame, :, :2] = pose
        keypoints_3d[frame, :, 2] = 1.0
    return {
        "keypoints_3d": keypoints_3d,
        "keypoints_2d": keypoints_2d,
        "scores": scores,
        "timestamps": timestamps,
    }


def process_upload(
    video_bytes: bytes,
    filename: str,
    *,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
    shot_id: str | None = None,
    source_type: str = "phone",
) -> UploadResult:
    """Catalog one upload and return the match plus dual playback frames."""
    if not video_bytes:
        raise ValueError("upload is empty")
    resolved_shot_id = shot_id if shot_id is not None else _shot_id_from_filename(filename)
    if fixture_mode():
        pose = fixture_pose_arrays()
        quality_flags = FIXTURE_QUALITY_FLAGS
        labels = {"camera_view": "sideline"}
        fps = FIXTURE_FPS
        match = fixture_match_result()
    else:
        pose, fps, quality_flags, labels = _extract_upload_pose(video_bytes, filename)
        match = None
    record = save_shot(
        resolved_shot_id,
        pose["keypoints_3d"],
        pose["keypoints_2d"],
        pose["scores"],
        pose["timestamps"],
        source_type=source_type,
        fps=fps,
        quality_flags=quality_flags,
        labels=labels,
        keypoints_3d_smooth=pose.get("keypoints_3d_smooth"),
        keypoints_2d_smooth=pose.get("keypoints_2d_smooth"),
        processed_root=DEFAULT_PROCESSED_ROOT if processed_root is None else processed_root,
        catalog_path=DEFAULT_CATALOG_PATH if catalog_path is None else catalog_path,
    )
    if match is None:
        features = analyze_shot(record)
        library = load_library(_library_root())
        match = match_shot(features.base_features, features.upper_features, library)
        write_shot_features(
            record.record_dir,
            ShotFeatures(
                phases=features.phases,
                base_features=features.base_features,
                upper_features=features.upper_features,
                match={
                    "base_player_id": match.base_player_id,
                    "upper_player_id": match.upper_player_id,
                    "base_distance": match.base_distance,
                    "upper_distance": match.upper_distance,
                },
            ),
        )
    joints = pose.get("keypoints_2d_smooth", pose["keypoints_2d"])
    user_frames, match_frames = dual_playback_frames(
        joints,
        pose["scores"],
        joints,
        pose["scores"],
    )
    return UploadResult(
        record=record,
        match=match,
        user_frames=user_frames,
        match_frames=match_frames,
        quality_flags=tuple(quality_flags),
        labels=dict(labels),
    )


def resolve_data_roots() -> tuple[Path, Path]:
    """Return processed and catalog paths from HOOP_DATA_ROOT or package defaults."""
    data_root = os.environ.get("HOOP_DATA_ROOT", "").strip()
    if not data_root:
        return DEFAULT_PROCESSED_ROOT, DEFAULT_CATALOG_PATH
    root = Path(data_root)
    return root / "processed", root / "catalog" / "shots.sqlite"


def _library_root() -> Path:
    data_root = os.environ.get("HOOP_DATA_ROOT", "").strip()
    if data_root:
        return Path(data_root) / "library"
    return Path("data/library")


def _extract_upload_pose(
    video_bytes: bytes,
    filename: str,
) -> tuple[dict[str, np.ndarray], float, tuple[str, ...], dict[str, str]]:
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(video_bytes)
        temp_path = Path(handle.name)
    try:
        frames, fps = read_video_frames(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)

    height, width = frames[0].shape[:2]
    crop_boxes = [PersonBox(x1=0.0, y1=0.0, x2=float(width), y2=float(height)) for _ in frames]
    model = load_rtmw3d()

    def estimator(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return estimate_crop_pose(model, crop_bgr)

    keypoints_3d, keypoints_2d, scores = extract_pose_in_roi(frames, crop_boxes, estimator)
    timestamps = np.arange(len(frames), dtype=np.float32) / float(fps)
    pose = {
        "keypoints_3d": np.asarray(keypoints_3d, dtype=np.float32),
        "keypoints_2d": np.asarray(keypoints_2d, dtype=np.float32),
        "scores": np.asarray(scores, dtype=np.float32),
        "timestamps": timestamps,
        "keypoints_3d_smooth": smooth_joints(keypoints_3d),
        "keypoints_2d_smooth": smooth_joints(keypoints_2d),
    }
    flags = tuple(pose_quality_flags(scores, crop_boxes, width, height))
    return pose, float(fps), flags, {}


def _shot_id_from_filename(filename: str) -> str:
    stem = Path(filename).stem.strip() or "upload"
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in stem)
    return cleaned[:64] or "upload"


def _standing_pose(frame: int) -> np.ndarray:
    pose = np.zeros((JOINT_COUNT, 2), dtype=np.float32)
    lift = float(frame)
    pose[0] = (80.0, 28.0 - lift)
    pose[1] = (74.0, 24.0 - lift)
    pose[2] = (86.0, 24.0 - lift)
    pose[3] = (70.0, 28.0 - lift)
    pose[4] = (90.0, 28.0 - lift)
    pose[5] = (62.0, 48.0 - lift)
    pose[6] = (98.0, 48.0 - lift)
    pose[7] = (54.0, 70.0 - lift)
    pose[8] = (108.0, 62.0 - 2.0 * lift)
    pose[9] = (50.0, 92.0 - lift)
    pose[10] = (112.0, 40.0 - 3.0 * lift)
    pose[11] = (68.0, 88.0)
    pose[12] = (92.0, 88.0)
    pose[13] = (66.0, 118.0)
    pose[14] = (96.0, 118.0)
    pose[15] = (64.0, 146.0)
    pose[16] = (98.0, 146.0)
    return pose
