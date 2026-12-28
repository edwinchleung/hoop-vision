"""NBA motion library loader from fixture shot records."""

from __future__ import annotations

from dataclasses import replace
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
    *,
    shot_id: str | None = None,
) -> ShotRecord:
    """Catalog one fixture jump shot and write Base/Upper features onto shot.json."""
    joints = jumpshot_keypoints_2d()
    frame_count = int(joints.shape[0])
    scores = np.full((frame_count, JOINT_COUNT), 0.95, dtype=np.float32)
    timestamps = np.arange(frame_count, dtype=np.float32) / 30.0
    record = save_shot(
        shot_id or f"shot-{player_id}-001",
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


def _curve(start: float, step: float = 0.0) -> list[float]:
    return [start + index * step for index in range(32)]


def _base_features(
    *,
    knee: float,
    hip_drop: float,
    stance_width: float,
    feet_vs_shoulders: float,
    feet_minus_shoulders: float,
    knee_step: float = 0.0,
) -> dict[str, object]:
    return {
        "knee_flexion_curve": _curve(knee, knee_step),
        "hip_drop": hip_drop,
        "stance_width": stance_width,
        "feet_vs_shoulders": feet_vs_shoulders,
        "feet_minus_shoulders": feet_minus_shoulders,
    }


def _upper_features(
    *,
    elbow_flare: float,
    set_point_height: float,
    release_angle: float,
    wrist: float,
    wrist_step: float = 0.0,
) -> dict[str, object]:
    return {
        "elbow_flare": elbow_flare,
        "set_point_height": set_point_height,
        "release_angle": release_angle,
        "wrist_path_timing": _curve(wrist, wrist_step),
    }


def _record_with_features(
    template: ShotRecord,
    *,
    shot_id: str,
    player_id: str,
    player_name: str | None,
    base_features: dict[str, object],
    upper_features: dict[str, object],
) -> ShotRecord:
    return replace(
        template,
        meta=replace(
            template.meta,
            shot_id=shot_id,
            player_name=player_name,
            labels={**template.meta.labels, "player_id": player_id},
        ),
        shot=replace(
            template.shot,
            base_features=base_features,
            upper_features=upper_features,
        ),
    )


def test_two_analyzed_shots_collapse_to_one_library_player(tmp_path: Path) -> None:
    """Two analyzed shots with the same player_id become one library player."""
    first = _save_analyzed_player_record(
        tmp_path, "curry", "Stephen Curry", shot_id="shot-curry-001"
    )
    second = _save_analyzed_player_record(
        tmp_path, "curry", "Stephen Curry", shot_id="shot-curry-002"
    )
    library_root = tmp_path / "library"

    build_library_from_records(library_root, [first, second])
    players = load_library(library_root)

    assert [player.player_id for player in players] == ["curry"]
    assert players[0].player_name == "Stephen Curry"


def test_scalar_features_equal_median_of_player_shots(tmp_path: Path) -> None:
    """Scalar Base and Upper features are the median across a player's shots."""
    template = _save_analyzed_player_record(tmp_path, "curry", "Stephen Curry")
    first = _record_with_features(
        template,
        shot_id="shot-curry-a",
        player_id="curry",
        player_name="Stephen Curry",
        base_features=_base_features(
            knee=10.0,
            hip_drop=1.0,
            stance_width=2.0,
            feet_vs_shoulders=3.0,
            feet_minus_shoulders=4.0,
        ),
        upper_features=_upper_features(
            elbow_flare=5.0,
            set_point_height=6.0,
            release_angle=7.0,
            wrist=8.0,
        ),
    )
    second = _record_with_features(
        template,
        shot_id="shot-curry-b",
        player_id="curry",
        player_name="Stephen Curry",
        base_features=_base_features(
            knee=30.0,
            hip_drop=5.0,
            stance_width=6.0,
            feet_vs_shoulders=7.0,
            feet_minus_shoulders=8.0,
        ),
        upper_features=_upper_features(
            elbow_flare=9.0,
            set_point_height=10.0,
            release_angle=11.0,
            wrist=12.0,
        ),
    )
    library_root = tmp_path / "library"

    build_library_from_records(library_root, [first, second])
    player = load_library(library_root)[0]

    assert player.base_features["hip_drop"] == 3.0
    assert player.base_features["stance_width"] == 4.0
    assert player.base_features["feet_vs_shoulders"] == 5.0
    assert player.base_features["feet_minus_shoulders"] == 6.0
    assert player.upper_features["elbow_flare"] == 7.0
    assert player.upper_features["set_point_height"] == 8.0
    assert player.upper_features["release_angle"] == 9.0


def test_curve_features_equal_elementwise_median(tmp_path: Path) -> None:
    """Resampled curves store the element-wise median across a player's shots."""
    template = _save_analyzed_player_record(tmp_path, "curry", "Stephen Curry")
    first = _record_with_features(
        template,
        shot_id="shot-curry-a",
        player_id="curry",
        player_name="Stephen Curry",
        base_features=_base_features(
            knee=10.0,
            hip_drop=1.0,
            stance_width=2.0,
            feet_vs_shoulders=3.0,
            feet_minus_shoulders=4.0,
            knee_step=1.0,
        ),
        upper_features=_upper_features(
            elbow_flare=5.0,
            set_point_height=6.0,
            release_angle=7.0,
            wrist=20.0,
            wrist_step=0.5,
        ),
    )
    second = _record_with_features(
        template,
        shot_id="shot-curry-b",
        player_id="curry",
        player_name="Stephen Curry",
        base_features=_base_features(
            knee=30.0,
            hip_drop=5.0,
            stance_width=6.0,
            feet_vs_shoulders=7.0,
            feet_minus_shoulders=8.0,
            knee_step=1.0,
        ),
        upper_features=_upper_features(
            elbow_flare=9.0,
            set_point_height=10.0,
            release_angle=11.0,
            wrist=40.0,
            wrist_step=0.5,
        ),
    )
    library_root = tmp_path / "library"

    build_library_from_records(library_root, [first, second])
    player = load_library(library_root)[0]

    expected_knee = _curve(20.0, 1.0)
    expected_wrist = _curve(30.0, 0.5)
    assert player.base_features["knee_flexion_curve"] == expected_knee
    assert player.upper_features["wrist_path_timing"] == expected_wrist
    assert len(player.base_features["knee_flexion_curve"]) == 32
    assert len(player.upper_features["wrist_path_timing"]) == 32


def test_single_shot_round_trips_original_features(tmp_path: Path) -> None:
    """A single shot for a player stores the same Base and Upper feature values."""
    record = _save_analyzed_player_record(tmp_path, "curry", "Stephen Curry")
    library_root = tmp_path / "library"

    build_library_from_records(library_root, [record])
    player = load_library(library_root)[0]

    assert player.player_id == "curry"
    for key in REQUIRED_BASE_KEYS:
        assert player.base_features[key] == record.shot.base_features[key]
    for key in REQUIRED_UPPER_KEYS:
        assert player.upper_features[key] == record.shot.upper_features[key]
