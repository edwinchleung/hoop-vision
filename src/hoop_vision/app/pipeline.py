"""Process a Jumpshot Creator upload and catalog the shot."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.app.view import (
    dual_playback_frames,
    fixture_match_result,
    overlay_frames,
    placeholder_match_frames,
)
from hoop_vision.data.records import save_shot
from hoop_vision.data.schema import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_PROCESSED_ROOT,
    ShotFeatures,
    ShotRecord,
)
from hoop_vision.ingest.broadcast import lock_broadcast_shooter
from hoop_vision.ingest.crop import crop_shooter_boxes
from hoop_vision.ingest.detect import (
    BALL_WEIGHTS_NAME,
    PLAYERS_WEIGHTS_NAME,
    detect_frame,
    load_basketball_detector,
    resolve_model_root,
)
from hoop_vision.ingest.phone import PersonBox, lock_phone_shooter
from hoop_vision.match.library import LIBRARY_INDEX_NAME, load_library
from hoop_vision.match.match import MatchResult, match_shot
from hoop_vision.pose.extract import (
    POSE_MODEL_ID,
    estimate_crop_pose,
    extract_pose_in_roi,
    load_rtmw3d,
    pose_quality_flags,
    pose_weights_path,
    read_video_frames,
)
from hoop_vision.pose.smooth import smooth_joints
from hoop_vision.qa.metrics import pose_coverage
from hoop_vision.qa.thresholds import DEFAULT_THRESHOLDS
from hoop_vision.shot.features import analyze_shot, write_shot_features
from hoop_vision.versioning import file_sha256

FIXTURE_FRAME_COUNT = 8
FIXTURE_FPS = 30.0
JOINT_COUNT = 17
FIXTURE_QUALITY_FLAGS = ("cropped_body",)
FIXTURE_MODEL_IDS = {"detector": "fixture-detector", "pose": "fixture-pose"}
FIXTURE_MODEL_HASHES = {"detector": "fixture", "pose": "fixture"}
LIVE_DETECTOR_ID = "basketball-players"


@dataclass(frozen=True, slots=True)
class UploadResult:
    """Cataloged upload plus match, warning flags, and playback frames."""

    record: ShotRecord
    match: MatchResult
    user_frames: np.ndarray
    match_frames: np.ndarray
    quality_flags: tuple[str, ...]
    labels: dict[str, str]
    match_pose_placeholder: bool = False


def fixture_mode() -> bool:
    """Return True when HOOP_UI_FIXTURE is set to 1."""
    return os.environ.get("HOOP_UI_FIXTURE", "").strip() == "1"


def fixture_pose_arrays() -> dict[str, np.ndarray]:
    """Return deterministic COCO-17 pose arrays for CPU fixture runs."""
    return _pose_arrays(_standing_pose)


def fixture_match_pose_arrays() -> dict[str, np.ndarray]:
    """Return a distinct Booker-like match skeleton for fixture playback."""
    return _pose_arrays(_booker_pose)


def process_upload(
    video_bytes: bytes,
    filename: str,
    *,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
    shot_id: str | None = None,
    source_type: str = "phone",
    shooting_side: str = "right",
    click_xy: tuple[float, float] | None = None,
) -> UploadResult:
    """Catalog one upload and return the match plus dual playback frames."""
    if not video_bytes:
        raise ValueError("upload is empty")
    resolved_shot_id = shot_id if shot_id is not None else _shot_id_from_filename(filename)
    match_pose_placeholder = False
    if fixture_mode():
        pose = fixture_pose_arrays()
        match_pose = fixture_match_pose_arrays()
        quality_flags = FIXTURE_QUALITY_FLAGS
        labels = {"camera_view": "sideline"}
        fps = FIXTURE_FPS
        match = fixture_match_result()
        model_ids = FIXTURE_MODEL_IDS
        model_hashes = FIXTURE_MODEL_HASHES
    else:
        _require_live_artifacts()
        pose, fps, quality_flags, labels = _extract_upload_pose(
            video_bytes,
            filename,
            source_type,
            click_xy=click_xy,
        )
        match = None
        match_pose = None
        match_pose_placeholder = True
        model_ids, model_hashes = _live_model_stamps()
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
        model_ids=model_ids,
        model_hashes=model_hashes,
        keypoints_3d_smooth=pose.get("keypoints_3d_smooth"),
        keypoints_2d_smooth=pose.get("keypoints_2d_smooth"),
        processed_root=DEFAULT_PROCESSED_ROOT if processed_root is None else processed_root,
        catalog_path=DEFAULT_CATALOG_PATH if catalog_path is None else catalog_path,
    )
    if match is None:
        features = analyze_shot(record, shooting_side=shooting_side)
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
    if match_pose is None:
        user_frames = overlay_frames(joints, pose["scores"])
        match_frames = placeholder_match_frames(int(user_frames.shape[0]))
    else:
        user_frames, match_frames = dual_playback_frames(
            joints,
            pose["scores"],
            match_pose["keypoints_2d"],
            match_pose["scores"],
            shooting_side=shooting_side,
            dtw_path=match.upper_dtw_path,
        )
    return UploadResult(
        record=record,
        match=match,
        user_frames=user_frames,
        match_frames=match_frames,
        quality_flags=tuple(quality_flags),
        labels=dict(labels),
        match_pose_placeholder=match_pose_placeholder,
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


def _require_live_artifacts() -> None:
    root = resolve_model_root()
    for name in (PLAYERS_WEIGHTS_NAME, BALL_WEIGHTS_NAME):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing basketball detector weights: {path}")
    pose_path = pose_weights_path()
    if not pose_path.is_file():
        raise FileNotFoundError(f"missing RTMW3D-X weights: {pose_path}")
    library_index = _library_root() / LIBRARY_INDEX_NAME
    if not library_index.is_file():
        raise FileNotFoundError(f"missing library.json: {library_index}")


def _live_model_stamps() -> tuple[dict[str, str], dict[str, str]]:
    model_root = resolve_model_root()
    pose_weights = pose_weights_path()
    return (
        {"detector": LIVE_DETECTOR_ID, "pose": POSE_MODEL_ID},
        {
            "detector": _detector_weights_hash(model_root),
            "pose": file_sha256(pose_weights),
        },
    )


def _detector_weights_hash(model_root: Path) -> str:
    """Return a SHA-256 stamp covering player and ball detector weights."""
    digest = hashlib.sha256()
    digest.update(file_sha256(model_root / PLAYERS_WEIGHTS_NAME).encode("ascii"))
    digest.update(file_sha256(model_root / BALL_WEIGHTS_NAME).encode("ascii"))
    return digest.hexdigest()


def _extract_upload_pose(
    video_bytes: bytes,
    filename: str,
    source_type: str,
    *,
    click_xy: tuple[float, float] | None = None,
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
    crop_boxes = _lock_and_crop(frames, source_type, width, height, click_xy=click_xy)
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
    flags = list(pose_quality_flags(scores, crop_boxes, width, height))
    coverage = pose_coverage(scores, DEFAULT_THRESHOLDS.min_joint_score)
    if coverage < DEFAULT_THRESHOLDS.min_pose_coverage:
        flags.append("occluded")
    labels = {"camera_view": _camera_view(keypoints_2d, scores)}
    return pose, float(fps), tuple(flags), labels


def _lock_and_crop(
    frames: list[np.ndarray],
    source_type: str,
    frame_width: int,
    frame_height: int,
    *,
    click_xy: tuple[float, float] | None = None,
) -> list[PersonBox]:
    detector = load_basketball_detector()
    detections = []
    balls = []
    for frame in frames:
        people, ball = detect_frame(detector, frame)
        detections.append(people)
        balls.append(ball)
    if source_type == "broadcast":
        locked = lock_broadcast_shooter(detections, balls, click_xy=click_xy).boxes
    else:
        locked = lock_phone_shooter(detections, click_xy=click_xy).boxes
    return crop_shooter_boxes(locked, frame_width, frame_height)


def _camera_view(keypoints_2d: np.ndarray, scores: np.ndarray) -> str:
    """Return frontal when both ears are visible and shoulders are wide, else sideline."""
    joints = np.asarray(keypoints_2d, dtype=np.float64)
    score_arr = np.asarray(scores, dtype=np.float64)
    visible = score_arr >= DEFAULT_THRESHOLDS.min_joint_score
    frontal_frames = 0
    for index in range(joints.shape[0]):
        if not (
            visible[index, 3] and visible[index, 4] and visible[index, 5] and visible[index, 6]
        ):
            continue
        shoulder_width = abs(float(joints[index, 6, 0] - joints[index, 5, 0]))
        torso = abs(
            0.5 * float(joints[index, 11, 1] + joints[index, 12, 1])
            - 0.5 * float(joints[index, 5, 1] + joints[index, 6, 1])
        )
        if torso > 1.0 and shoulder_width / torso >= 0.7:
            frontal_frames += 1
    if joints.shape[0] > 0 and frontal_frames / joints.shape[0] >= 0.6:
        return "frontal"
    return "sideline"


def _shot_id_from_filename(filename: str) -> str:
    stem = Path(filename).stem.strip() or "upload"
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in stem)
    return cleaned[:64] or "upload"


def _pose_arrays(pose_fn: Callable[[int], np.ndarray]) -> dict[str, np.ndarray]:
    timestamps = np.arange(FIXTURE_FRAME_COUNT, dtype=np.float32) / FIXTURE_FPS
    keypoints_2d = np.zeros((FIXTURE_FRAME_COUNT, JOINT_COUNT, 2), dtype=np.float32)
    keypoints_3d = np.zeros((FIXTURE_FRAME_COUNT, JOINT_COUNT, 3), dtype=np.float32)
    scores = np.full((FIXTURE_FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32)
    for frame in range(FIXTURE_FRAME_COUNT):
        pose = pose_fn(frame)
        keypoints_2d[frame] = pose
        keypoints_3d[frame, :, :2] = pose
        keypoints_3d[frame, :, 2] = 1.0
    return {
        "keypoints_3d": keypoints_3d,
        "keypoints_2d": keypoints_2d,
        "scores": scores,
        "timestamps": timestamps,
    }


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


def _booker_pose(frame: int) -> np.ndarray:
    pose = np.zeros((JOINT_COUNT, 2), dtype=np.float32)
    lift = 0.6 * float(frame)
    pose[0] = (78.0, 34.0 - lift)
    pose[1] = (72.0, 30.0 - lift)
    pose[2] = (84.0, 30.0 - lift)
    pose[3] = (66.0, 34.0 - lift)
    pose[4] = (90.0, 34.0 - lift)
    pose[5] = (56.0, 54.0 - lift)
    pose[6] = (102.0, 54.0 - lift)
    pose[7] = (42.0, 78.0 - lift)
    pose[8] = (118.0, 70.0 - 1.4 * lift)
    pose[9] = (36.0, 100.0 - lift)
    pose[10] = (124.0, 52.0 - 2.2 * lift)
    pose[11] = (60.0, 92.0)
    pose[12] = (98.0, 92.0)
    pose[13] = (52.0, 122.0)
    pose[14] = (108.0, 122.0)
    pose[15] = (46.0, 148.0)
    pose[16] = (116.0, 148.0)
    return pose
