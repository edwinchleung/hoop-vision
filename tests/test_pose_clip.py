"""Shared clip pose extraction and detector hashing."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from hoop_vision.ingest.phone import PersonBox
from hoop_vision.versioning import file_sha256

FRAME_COUNT = 20
JOINT_COUNT = 17


def test_detector_weights_hash_covers_player_and_ball_weights(tmp_path: Path) -> None:
    """Detector hash stamps both basketball player and ball weight files."""
    from hoop_vision.ingest.detect import detector_weights_hash

    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "basketball-players.pt").write_bytes(b"player-weights")
    (model_root / "basketball-ball.pt").write_bytes(b"ball-weights")

    expected = hashlib.sha256()
    expected.update(file_sha256(model_root / "basketball-players.pt").encode("ascii"))
    expected.update(file_sha256(model_root / "basketball-ball.pt").encode("ascii"))

    assert detector_weights_hash(model_root) == expected.hexdigest()


def test_model_weight_hashes_include_pose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Provenance hashes include detector digest and pose weight SHA-256."""
    from hoop_vision.ingest.detect import detector_weights_hash, model_weight_hashes

    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "basketball-players.pt").write_bytes(b"player-weights")
    (model_root / "basketball-ball.pt").write_bytes(b"ball-weights")
    pose_path = tmp_path / "rtmw3d-x.onnx"
    pose_path.write_bytes(b"pose-weights")
    monkeypatch.setattr("hoop_vision.pose.extract.pose_weights_path", lambda: pose_path)

    hashes = model_weight_hashes(model_root)

    assert hashes["detector"] == detector_weights_hash(model_root)
    assert hashes["pose"] == file_sha256(pose_path)


def test_extract_clip_pose_applies_quality_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared clip helper returns smoothed pose arrays, fps, and quality flags."""
    from hoop_vision.pose.clip import extract_clip_pose

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"clip")
    frame = np.zeros((120, 80, 3), dtype=np.uint8)
    monkeypatch.setattr(
        "hoop_vision.pose.clip.probe_video",
        lambda _path: (FRAME_COUNT, 30.0),
    )
    monkeypatch.setattr(
        "hoop_vision.pose.clip.iter_video_frames",
        lambda _path: (iter([frame] * FRAME_COUNT), 30.0),
    )
    crop = PersonBox(x1=1.0, y1=1.0, x2=79.0, y2=119.0)
    from hoop_vision.ingest.clip_lock import ClipLockResult

    monkeypatch.setattr(
        "hoop_vision.pose.clip.lock_clip",
        lambda *_args, **_kwargs: ClipLockResult(
            crop_boxes=[crop] * FRAME_COUNT,
            snapshot=None,
        ),
    )
    monkeypatch.setattr("hoop_vision.pose.clip.load_rtmw3d", lambda: object())
    monkeypatch.setattr(
        "hoop_vision.pose.clip.estimate_crop_pose",
        lambda _model, _crop: (
            np.zeros((17, 3), dtype=np.float32),
            np.zeros((17, 2), dtype=np.float32),
            np.full(17, 0.95, dtype=np.float32),
        ),
    )

    def fake_pose(_frames, _boxes, _est):
        keypoints_3d = np.zeros((FRAME_COUNT, JOINT_COUNT, 3), dtype=np.float32)
        keypoints_2d = np.zeros((FRAME_COUNT, JOINT_COUNT, 2), dtype=np.float32)
        scores = np.full((FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32)
        return keypoints_3d, keypoints_2d, scores

    monkeypatch.setattr("hoop_vision.pose.clip.extract_pose_in_roi", fake_pose)

    pose, fps, flags, _snapshot = extract_clip_pose(video_path, "phone")

    assert fps == 30.0
    assert pose["keypoints_3d"].shape == (FRAME_COUNT, JOINT_COUNT, 3)
    assert pose["keypoints_2d_smooth"].shape == pose["keypoints_2d"].shape
    assert pose["timestamps"].shape == (FRAME_COUNT,)
    assert "cropped_body" not in flags
    assert "occluded" not in flags


def test_extract_clip_pose_streams_without_read_video_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Creator clip pose streams decode instead of loading every BGR frame."""
    import cv2

    from hoop_vision.ingest.clip_lock import ClipLockResult
    from hoop_vision.pose.clip import extract_clip_pose

    video_path = tmp_path / "clip.mp4"
    frame = np.zeros((120, 80, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (80, 120),
    )
    for _ in range(FRAME_COUNT):
        writer.write(frame)
    writer.release()

    def fail_read(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("production path must not call read_video_frames")

    monkeypatch.setattr("hoop_vision.pose.extract.read_video_frames", fail_read)
    import hoop_vision.pose.clip as clip_mod

    if hasattr(clip_mod, "read_video_frames"):
        monkeypatch.setattr(clip_mod, "read_video_frames", fail_read)
    crop = PersonBox(x1=1.0, y1=1.0, x2=79.0, y2=119.0)
    monkeypatch.setattr(
        "hoop_vision.pose.clip.lock_clip",
        lambda *_args, **_kwargs: ClipLockResult(
            crop_boxes=[crop] * FRAME_COUNT,
            snapshot=None,
        ),
    )
    monkeypatch.setattr("hoop_vision.pose.clip.load_rtmw3d", lambda: object())
    monkeypatch.setattr(
        "hoop_vision.pose.clip.estimate_crop_pose",
        lambda _model, _crop: (
            np.zeros((17, 3), dtype=np.float32),
            np.zeros((17, 2), dtype=np.float32),
            np.full(17, 0.95, dtype=np.float32),
        ),
    )

    pose, fps, _flags, _snapshot = extract_clip_pose(video_path, "phone")

    assert fps == 30.0
    assert pose["keypoints_3d"].shape == (FRAME_COUNT, JOINT_COUNT, 3)
    assert pose["timestamps"].shape == (FRAME_COUNT,)
