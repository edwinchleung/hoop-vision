"""Catalog-backed library pose loading for live match playback."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from hoop_vision.app.pipeline import fixture_match_pose_arrays, process_upload
from hoop_vision.data import load_shot, save_shot
from hoop_vision.data.catalog_pose import (
    latest_catalog_for_player,
    load_catalog_match_pose,
)
from hoop_vision.data.playback import pose_playback_arrays
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.match.library import build_library_from_records
from hoop_vision.match.match import CoachingDeltas, MatchResult
from hoop_vision.shot.features import analyze_shot, write_shot_features


def _match(
    base_player_id: str = "curry",
    upper_player_id: str = "booker",
) -> MatchResult:
    return MatchResult(
        base_player_id=base_player_id,
        upper_player_id=upper_player_id,
        base_distance=0.1,
        upper_distance=0.2,
        base_dtw_path=((0, 0), (1, 1)),
        upper_dtw_path=((0, 0), (1, 1)),
        deltas=CoachingDeltas(
            hip_drop=0.01,
            stance_width=0.01,
            knee_flexion_mean=1.0,
            elbow_flare=0.01,
            set_point_height=0.01,
            release_angle=1.0,
            wrist_path_mean=0.01,
            coaching=("fixture coaching",),
        ),
    )


def _clip_bytes(path: Path, frame_count: int = 20) -> bytes:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    for index in range(frame_count):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:] = (20 + index, 40, 80)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def _library_jumpshot(frame_count: int = 20) -> np.ndarray:
    joints = np.zeros((frame_count, 17, 2), dtype=np.float32)
    for frame in range(frame_count):
        flex = 1.0 if frame == 4 else max(0.0, 1.0 - abs(frame - 4) / 6.0)
        wrist_y = 95.0 - 4.0 * frame if frame <= 10 else 18.0 + 3.0 * (frame - 14)
        if frame == 10:
            wrist_y = 35.0
        if frame == 14:
            wrist_y = 18.0
        joints[frame, 0] = (60.0, 20.0)
        joints[frame, 5] = (40.0, 50.0)
        joints[frame, 6] = (80.0, 50.0)
        joints[frame, 7] = (35.0, 80.0)
        joints[frame, 8] = (85.0, 55.0)
        joints[frame, 9] = (35.0, 100.0)
        joints[frame, 10] = (90.0, wrist_y)
        joints[frame, 11] = (48.0, 100.0 + 12.0 * flex)
        joints[frame, 12] = (72.0, 100.0 + 12.0 * flex)
        joints[frame, 13] = (48.0 - 22.0 * flex, 140.0)
        joints[frame, 14] = (72.0 + 22.0 * flex, 140.0)
        joints[frame, 15] = (40.0, 180.0)
        joints[frame, 16] = (80.0, 180.0)
    return joints


def _write_match_library(library_root: Path, source_root: Path) -> None:
    joints = _library_jumpshot()
    scores = np.full((joints.shape[0], 17), 0.95, dtype=np.float32)
    timestamps = np.arange(joints.shape[0], dtype=np.float32) / 30.0
    keypoints_3d = np.zeros((joints.shape[0], 17, 3), dtype=np.float32)
    keypoints_3d[:, :, :2] = joints
    record = save_shot(
        "lib-curry",
        keypoints_3d,
        joints,
        scores,
        timestamps,
        source_type="phone",
        fps=30.0,
        labels={"player_id": "curry"},
        processed_root=source_root / "processed",
        catalog_path=source_root / "catalog" / "shots.sqlite",
    )
    features = analyze_shot(record)
    write_shot_features(record.record_dir, features)
    loaded = load_shot(
        "lib-curry",
        record.meta.run_id,
        processed_root=source_root / "processed",
        catalog_path=source_root / "catalog" / "shots.sqlite",
    )
    build_library_from_records(library_root, [loaded])


def _catalog_labeled_pose(
    *,
    player_id: str,
    keypoints_2d: np.ndarray,
    processed_root: Path,
    catalog_path: Path,
    shot_id: str | None = None,
    keypoints_2d_smooth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Write one cataloged library shot and return playback joints and scores."""
    resolved_shot_id = shot_id if shot_id is not None else f"catalog-{player_id}-{uuid4().hex[:8]}"
    scores = np.full((keypoints_2d.shape[0], 17), 0.95, dtype=np.float32)
    timestamps = np.arange(keypoints_2d.shape[0], dtype=np.float32) / 30.0
    keypoints_3d = np.zeros((keypoints_2d.shape[0], 17, 3), dtype=np.float32)
    keypoints_3d[:, :, :2] = keypoints_2d
    record = save_shot(
        resolved_shot_id,
        keypoints_3d,
        keypoints_2d,
        scores,
        timestamps,
        source_type="phone",
        fps=30.0,
        labels={"player_id": player_id},
        keypoints_2d_smooth=keypoints_2d_smooth,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    reloaded = load_shot(
        record.meta.shot_id,
        record.meta.run_id,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    joints, playback_scores, _ = pose_playback_arrays(reloaded)
    return joints, playback_scores


def _live_upload_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "basketball-players.pt").write_bytes(b"player-weights")
    (model_root / "basketball-ball.pt").write_bytes(b"ball-weights")
    (model_root / "rtmw3d-x.onnx").write_bytes(b"pose-weights")
    monkeypatch.setenv("HOOP_MODEL_ROOT", str(model_root))
    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    _write_match_library(tmp_path / "library", tmp_path / "library-src")
    return processed_root, catalog_path


def _patch_live_pose_extract(monkeypatch: pytest.MonkeyPatch) -> None:
    pose_frames = {"index": 0}
    library_pose = _library_jumpshot()

    def fake_detect_people(_detector: object, _frame: np.ndarray) -> list[PersonBox]:
        return [PersonBox(x1=100.0, y1=50.0, x2=180.0, y2=190.0, score=0.95)]

    def fake_estimate(
        _model: object, crop_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        height, width = crop_bgr.shape[:2]
        source = library_pose[pose_frames["index"]]
        pose_frames["index"] += 1
        joints = source.copy()
        joints[:, 0] *= float(width) / 120.0
        joints[:, 1] *= float(height) / 200.0
        scores = np.full((17,), 0.95, dtype=np.float32)
        joints_3d = np.zeros((17, 3), dtype=np.float32)
        joints_3d[:, :2] = joints
        return joints_3d, joints, scores

    monkeypatch.setattr(
        "hoop_vision.ingest.clip_lock.load_basketball_detector", lambda *_a, **_k: object()
    )
    monkeypatch.setattr("hoop_vision.ingest.clip_lock.detect_people_frame", fake_detect_people)
    monkeypatch.setattr("hoop_vision.pose.clip.load_rtmw3d", lambda *_a, **_k: object())
    monkeypatch.setattr("hoop_vision.pose.clip.estimate_crop_pose", fake_estimate)


def test_latest_catalog_for_player_returns_newest_labels_match(tmp_path: Path) -> None:
    """latest_catalog_for_player picks the newest catalog row for labels.player_id."""
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    _catalog_labeled_pose(
        player_id="booker",
        keypoints_2d=_library_jumpshot(4),
        shot_id="catalog-booker-old",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    second_joints = _library_jumpshot(6) + 5.0
    _catalog_labeled_pose(
        player_id="booker",
        keypoints_2d=second_joints,
        shot_id="catalog-booker-new",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    shot_id, run_id = latest_catalog_for_player("booker", catalog_path=catalog_path)
    assert shot_id == "catalog-booker-new"
    assert run_id is not None
    loaded = load_catalog_match_pose(
        "booker",
        "curry",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    assert loaded is not None
    player_id, joints, _scores = loaded
    assert player_id == "booker"
    np.testing.assert_array_equal(joints, second_joints)


def test_load_catalog_match_pose_prefers_upper_then_base(tmp_path: Path) -> None:
    """Upper Release player id is tried before Base when loading catalog poses."""
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    booker_joints = fixture_match_pose_arrays()["keypoints_2d"]
    curry_joints = _library_jumpshot() + 12.0
    _catalog_labeled_pose(
        player_id="booker",
        keypoints_2d=booker_joints,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    _catalog_labeled_pose(
        player_id="curry",
        keypoints_2d=curry_joints,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    loaded = load_catalog_match_pose(
        "booker",
        "curry",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    assert loaded is not None
    player_id, joints, _scores = loaded
    assert player_id == "booker"
    np.testing.assert_array_equal(joints, booker_joints)


def _corrupt_pose_npz(processed_root: Path, shot_id: str, run_id: str) -> None:
    """Replace stored pose with arrays that fail schema validation on load."""
    record_dir = processed_root / shot_id / run_id
    pose_path = record_dir / "pose.npz"
    np.savez(
        pose_path,
        keypoints_3d=np.zeros((5, 17, 3), dtype=np.float32),
        keypoints_2d=np.zeros((3, 17, 2), dtype=np.float32),
        scores=np.zeros((5, 17), dtype=np.float32),
        timestamps=np.arange(5, dtype=np.float32),
    )


def test_load_catalog_match_pose_skips_invalid_pose_and_falls_back(tmp_path: Path) -> None:
    """Broken catalog pose for upper skips to base player when load_shot fails."""
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    booker_record_shot = f"catalog-booker-{uuid4().hex[:8]}"
    _catalog_labeled_pose(
        player_id="booker",
        keypoints_2d=fixture_match_pose_arrays()["keypoints_2d"],
        shot_id=booker_record_shot,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    booker_shot_id, booker_run_id = latest_catalog_for_player("booker", catalog_path=catalog_path)
    assert booker_shot_id == booker_record_shot
    assert booker_run_id is not None
    _corrupt_pose_npz(processed_root, booker_shot_id, booker_run_id)
    curry_joints = _library_jumpshot() + 18.0
    _catalog_labeled_pose(
        player_id="curry",
        keypoints_2d=curry_joints,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    loaded = load_catalog_match_pose(
        "booker",
        "curry",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    assert loaded is not None
    player_id, joints, _scores = loaded
    assert player_id == "curry"
    np.testing.assert_array_equal(joints, curry_joints)


def test_load_catalog_match_pose_falls_back_to_base(tmp_path: Path) -> None:
    """Base player pose loads when Upper has no catalog row."""
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    curry_joints = _library_jumpshot() + 15.0
    _catalog_labeled_pose(
        player_id="curry",
        keypoints_2d=curry_joints,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    loaded = load_catalog_match_pose(
        "thompson",
        "curry",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    assert loaded is not None
    player_id, joints, _scores = loaded
    assert player_id == "curry"
    np.testing.assert_array_equal(joints, curry_joints)


def test_load_catalog_match_pose_skips_truncated_npz(tmp_path: Path) -> None:
    """Truncated pose.npz files are skipped like other catalog load errors."""
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    _catalog_labeled_pose(
        player_id="booker",
        keypoints_2d=fixture_match_pose_arrays()["keypoints_2d"],
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    booker_shot_id, booker_run_id = latest_catalog_for_player("booker", catalog_path=catalog_path)
    assert booker_shot_id is not None
    assert booker_run_id is not None
    pose_path = processed_root / booker_shot_id / booker_run_id / "pose.npz"
    pose_path.write_bytes(b"not-a-valid-npz")
    curry_joints = _library_jumpshot() + 9.0
    _catalog_labeled_pose(
        player_id="curry",
        keypoints_2d=curry_joints,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    loaded = load_catalog_match_pose(
        "booker",
        "curry",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    assert loaded is not None
    player_id, joints, _scores = loaded
    assert player_id == "curry"
    np.testing.assert_array_equal(joints, curry_joints)


def test_live_upload_loads_cataloged_match_pose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live uploads fill match arrays from a cataloged library pose when present."""
    processed_root, catalog_path = _live_upload_env(tmp_path, monkeypatch)
    booker_raw = fixture_match_pose_arrays()["keypoints_2d"]
    booker_smooth = booker_raw + 2.0
    _catalog_labeled_pose(
        player_id="booker",
        keypoints_2d=booker_raw,
        keypoints_2d_smooth=booker_smooth,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    _patch_live_pose_extract(monkeypatch)
    monkeypatch.setattr("hoop_vision.app.pipeline.match_shot", lambda *_args, **_kw: _match())

    result = process_upload(
        _clip_bytes(tmp_path / "clip.mp4"),
        "clip.mp4",
        processed_root=processed_root,
        catalog_path=catalog_path,
        shot_id="live-match-pose",
    )

    assert result.match.upper_player_id == "booker"
    assert result.match_pose_player_id == "booker"
    assert result.match_pose_placeholder is False
    assert result.match_keypoints_2d is not None
    assert result.match_scores is not None
    user_joints, _, _ = pose_playback_arrays(result.record)
    assert result.match_keypoints_2d.shape[0] == user_joints.shape[0]
    assert result.match_scores.shape[0] == user_joints.shape[0]
    overlap = min(result.match_keypoints_2d.shape[0], user_joints.shape[0])
    assert not np.allclose(
        result.match_keypoints_2d[:overlap],
        user_joints[:overlap],
    )
    assert not np.array_equal(result.user_frames, result.match_frames)


def test_live_upload_keeps_placeholder_when_catalog_pose_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live uploads succeed with placeholder when cataloged pose cannot be loaded."""
    processed_root, catalog_path = _live_upload_env(tmp_path, monkeypatch)
    booker_record_shot = f"catalog-booker-{uuid4().hex[:8]}"
    _catalog_labeled_pose(
        player_id="booker",
        keypoints_2d=fixture_match_pose_arrays()["keypoints_2d"],
        shot_id=booker_record_shot,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    booker_shot_id, booker_run_id = latest_catalog_for_player("booker", catalog_path=catalog_path)
    assert booker_shot_id == booker_record_shot
    assert booker_run_id is not None
    _corrupt_pose_npz(processed_root, booker_shot_id, booker_run_id)
    _patch_live_pose_extract(monkeypatch)
    monkeypatch.setattr("hoop_vision.app.pipeline.match_shot", lambda *_args, **_kw: _match())

    result = process_upload(
        _clip_bytes(tmp_path / "clip.mp4"),
        "clip.mp4",
        processed_root=processed_root,
        catalog_path=catalog_path,
        shot_id="live-invalid-catalog-pose",
    )

    assert result.match.upper_player_id == "booker"
    assert result.match_pose_placeholder is True
    assert result.match_keypoints_2d is None
    assert result.match_scores is None


def test_live_upload_keeps_placeholder_without_catalog_pose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live uploads keep match placeholder when no cataloged library pose exists."""
    processed_root, catalog_path = _live_upload_env(tmp_path, monkeypatch)
    _patch_live_pose_extract(monkeypatch)

    result = process_upload(
        _clip_bytes(tmp_path / "clip.mp4"),
        "clip.mp4",
        processed_root=processed_root,
        catalog_path=catalog_path,
        shot_id="live-no-catalog-pose",
    )

    assert result.match_pose_placeholder is True
    assert result.match_keypoints_2d is None
    assert result.match_scores is None
