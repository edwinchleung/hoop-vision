"""Base and Upper motion features from fixture skeletons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hoop_vision.data import ShotRecord, load_shot, save_shot
from hoop_vision.shot.features import analyze_shot, write_shot_features

JOINT_COUNT = 17
FRAME_COUNT = 20
DIP_FRAME = 4
SET_FRAME = 10
RELEASE_FRAME = 14
RESAMPLE_COUNT = 32
REQUIRED_BASE_KEYS = (
    "knee_flexion_curve",
    "hip_drop",
    "stance_width",
    "feet_vs_shoulders",
    "feet_minus_shoulders",
)
REQUIRED_UPPER_KEYS = (
    "elbow_flare",
    "set_point_height",
    "release_angle",
    "wrist_path_timing",
)

LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16


def jumpshot_keypoints_2d(frame_count: int = FRAME_COUNT) -> np.ndarray:
    """Return a COCO-17 jump-shot clip with dip=4, set=10, release=14."""
    joints = np.zeros((frame_count, JOINT_COUNT, 2), dtype=np.float64)
    wrist_y = _wrist_y_series(frame_count)
    knee_flex = _knee_flex_series(frame_count)
    for t in range(frame_count):
        joints[t] = _standing_pose()
        flex = float(knee_flex[t])
        joints[t, RIGHT_HIP, 1] = 100.0 + 12.0 * flex
        joints[t, LEFT_HIP, 1] = 100.0 + 12.0 * flex
        joints[t, RIGHT_KNEE, 0] = 72.0 + 22.0 * flex
        joints[t, LEFT_KNEE, 0] = 48.0 - 22.0 * flex
        joints[t, RIGHT_WRIST, 1] = float(wrist_y[t])
        joints[t, RIGHT_ELBOW, 1] = 0.5 * (50.0 + float(wrist_y[t]))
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


def _wrist_y_series(frame_count: int) -> np.ndarray:
    ys = np.zeros(frame_count, dtype=np.float64)
    for t in range(frame_count):
        if t <= DIP_FRAME:
            ys[t] = 95.0 - 2.0 * t
        elif t <= SET_FRAME:
            ys[t] = 85.0 - 50.0 * (t - DIP_FRAME) / (SET_FRAME - DIP_FRAME)
        elif t <= SET_FRAME + 2:
            ys[t] = 40.0
        elif t <= RELEASE_FRAME:
            ys[t] = 40.0 - 22.0 * (t - (SET_FRAME + 2)) / (RELEASE_FRAME - (SET_FRAME + 2))
        else:
            ys[t] = 18.0 + 6.0 * (t - RELEASE_FRAME)
    ys[SET_FRAME] = 35.0
    ys[RELEASE_FRAME] = 18.0
    ys[SET_FRAME + 1] = 40.0
    return ys


def _knee_flex_series(frame_count: int) -> np.ndarray:
    flex = np.zeros(frame_count, dtype=np.float64)
    for t in range(frame_count):
        if t <= DIP_FRAME:
            flex[t] = t / DIP_FRAME
        else:
            flex[t] = max(0.0, 1.0 - (t - DIP_FRAME) / 6.0)
    flex[DIP_FRAME] = 1.0
    return flex


def _pose_3d_from_2d(keypoints_2d: np.ndarray) -> np.ndarray:
    keypoints_3d = np.zeros((keypoints_2d.shape[0], keypoints_2d.shape[1], 3), dtype=np.float32)
    keypoints_3d[:, :, :2] = keypoints_2d.astype(np.float32)
    return keypoints_3d


def _save_jumpshot_record(
    tmp_path: Path,
    shot_id: str = "shot-phases-001",
    keypoints_2d: np.ndarray | None = None,
    keypoints_2d_smooth: np.ndarray | None = None,
) -> ShotRecord:
    joints = jumpshot_keypoints_2d() if keypoints_2d is None else keypoints_2d
    frame_count = int(joints.shape[0])
    scores = np.full((frame_count, JOINT_COUNT), 0.95, dtype=np.float32)
    timestamps = np.arange(frame_count, dtype=np.float32) / 30.0
    return save_shot(
        shot_id,
        _pose_3d_from_2d(joints),
        joints.astype(np.float32),
        scores,
        timestamps,
        source_type="phone",
        fps=30.0,
        keypoints_2d_smooth=(
            None if keypoints_2d_smooth is None else keypoints_2d_smooth.astype(np.float32)
        ),
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )


def test_analyze_shot_returns_required_feature_keys(tmp_path: Path) -> None:
    """Fixture analysis fills phases and every required Base/Upper feature key."""
    record = _save_jumpshot_record(tmp_path)
    features = analyze_shot(record)

    assert features.phases == {"dip": DIP_FRAME, "set": SET_FRAME, "release": RELEASE_FRAME}
    assert features.match == {}
    for key in REQUIRED_BASE_KEYS:
        assert key in features.base_features
    for key in REQUIRED_UPPER_KEYS:
        assert key in features.upper_features

    knee_curve = features.base_features["knee_flexion_curve"]
    wrist_path = features.upper_features["wrist_path_timing"]
    assert isinstance(knee_curve, list) and len(knee_curve) == RESAMPLE_COUNT
    assert isinstance(wrist_path, list) and len(wrist_path) == RESAMPLE_COUNT
    assert all(isinstance(value, float) for value in knee_curve)
    assert all(isinstance(value, float) for value in wrist_path)
    assert isinstance(features.base_features["hip_drop"], float)
    assert isinstance(features.base_features["stance_width"], float)
    assert isinstance(features.upper_features["set_point_height"], float)
    assert isinstance(features.upper_features["release_angle"], float)


def test_analyze_shot_prefers_smoothed_2d_joints(tmp_path: Path) -> None:
    """Smoothed 2D joints drive phases when they are present on the record."""
    standing = np.stack([jumpshot_keypoints_2d()[0] for _ in range(FRAME_COUNT)])
    record = _save_jumpshot_record(
        tmp_path,
        shot_id="shot-smooth-phases",
        keypoints_2d=standing,
        keypoints_2d_smooth=jumpshot_keypoints_2d(),
    )

    features = analyze_shot(record)

    assert features.phases == {"dip": DIP_FRAME, "set": SET_FRAME, "release": RELEASE_FRAME}


def test_write_shot_features_updates_current_run_only(tmp_path: Path) -> None:
    """write_shot_features fills shot.json for the current run and leaves the prior run."""
    first = _save_jumpshot_record(tmp_path, shot_id="shot-write-features")
    first_shot = (first.record_dir / "shot.json").read_text(encoding="utf-8")
    second = _save_jumpshot_record(tmp_path, shot_id="shot-write-features")

    features = analyze_shot(second)
    write_shot_features(second.record_dir, features)

    written = json.loads((second.record_dir / "shot.json").read_text(encoding="utf-8"))
    assert written["phases"] == {"dip": DIP_FRAME, "set": SET_FRAME, "release": RELEASE_FRAME}
    assert written["match"] == {}
    for key in REQUIRED_BASE_KEYS:
        assert key in written["base_features"]
    for key in REQUIRED_UPPER_KEYS:
        assert key in written["upper_features"]
    assert (first.record_dir / "shot.json").read_text(encoding="utf-8") == first_shot

    loaded = load_shot(
        "shot-write-features",
        second.meta.run_id,
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )
    assert loaded.shot.phases["dip"] == DIP_FRAME
    assert loaded.record_dir == second.record_dir
