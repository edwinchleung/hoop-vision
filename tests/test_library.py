"""NBA motion library loader from fixture shot records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hoop_vision.data import ShotRecord, load_shot, save_shot
from hoop_vision.match.library import LibraryPlayer, build_library_from_records, load_library
from hoop_vision.shot import analyze_shot, write_shot_features

JOINT_COUNT = 17
FRAME_COUNT = 20
DIP_FRAME = 4
SET_FRAME = 10
RELEASE_FRAME = 14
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
FIXTURE_PLAYERS = (
    ("curry", "Stephen Curry"),
    ("thompson", "Klay Thompson"),
    ("durant", "Kevin Durant"),
    ("booker", "Devin Booker"),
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


def _save_analyzed_player_record(
    tmp_path: Path,
    player_id: str,
    player_name: str,
) -> ShotRecord:
    """Catalog one fixture jump shot and write Base/Upper features onto shot.json."""
    joints = jumpshot_keypoints_2d()
    frame_count = int(joints.shape[0])
    scores = np.full((frame_count, JOINT_COUNT), 0.95, dtype=np.float32)
    timestamps = np.arange(frame_count, dtype=np.float32) / 30.0
    record = save_shot(
        f"shot-{player_id}-001",
        _pose_3d_from_2d(joints),
        joints.astype(np.float32),
        scores,
        timestamps,
        source_type="broadcast",
        fps=30.0,
        player_name=player_name,
        labels={"player_id": player_id, "shot_type": "three"},
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )
    write_shot_features(record.record_dir, analyze_shot(record))
    return load_shot(
        record.meta.shot_id,
        record.meta.run_id,
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )


def _fixture_library(tmp_path: Path) -> tuple[Path, list[ShotRecord]]:
    records = [
        _save_analyzed_player_record(tmp_path, player_id, player_name)
        for player_id, player_name in FIXTURE_PLAYERS
    ]
    library_root = tmp_path / "library"
    build_library_from_records(library_root, records)
    return library_root, records


def test_load_library_returns_fixture_player_ids(tmp_path: Path) -> None:
    """Loader returns the four fixture player ids stored in the library index."""
    library_root, _records = _fixture_library(tmp_path)

    players = load_library(library_root)

    assert [player.player_id for player in players] == [
        player_id for player_id, _ in FIXTURE_PLAYERS
    ]
    assert [player.player_name for player in players] == [
        player_name for _, player_name in FIXTURE_PLAYERS
    ]
    assert all(isinstance(player, LibraryPlayer) for player in players)


def test_library_players_have_base_and_upper_feature_keys(tmp_path: Path) -> None:
    """Each stored player keeps the T10 Base and Upper feature keys."""
    library_root, records = _fixture_library(tmp_path)

    players = load_library(library_root)

    assert len(players) >= 4
    by_id = {player.player_id: player for player in players}
    for record in records:
        player = by_id[record.meta.labels["player_id"]]
        for key in REQUIRED_BASE_KEYS:
            assert key in player.base_features
            assert player.base_features[key] == record.shot.base_features[key]
        for key in REQUIRED_UPPER_KEYS:
            assert key in player.upper_features
            assert player.upper_features[key] == record.shot.upper_features[key]


def test_missing_library_raises(tmp_path: Path) -> None:
    """A library root without library.json raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_library(tmp_path / "missing-library")
