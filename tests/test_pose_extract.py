"""ROI pose mapping, catalog writes, quality flags, and pose QA."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from hoop_vision.data import load_shot
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.pose.extract import (
    extract_pose_in_roi,
    inspect_video_timing,
    iter_video_frame_range,
    iter_video_frames,
    map_crop_keypoints_to_frame,
    pose_quality_flags,
    probe_video,
    read_video_frames,
    save_pose_record,
    select_coco17,
)
from hoop_vision.pose.smooth import smooth_joints
from hoop_vision.qa.metrics import max_joint_jump, mean_confidence, pose_coverage
from hoop_vision.qa.thresholds import DEFAULT_THRESHOLDS
from hoop_vision.versioning import SCHEMA_VERSION

JOINT_COUNT = 17
WHOLEBODY_COUNT = 133
REPO_ROOT = Path(__file__).resolve().parents[1]


def _crop_box() -> PersonBox:
    """Return a shooter crop offset from the frame origin."""
    return PersonBox(x1=40.0, y1=20.0, x2=120.0, y2=180.0)


def _crop_local_pose(frame_count: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return crop-local COCO-17 joints with small per-frame motion."""
    keypoints_2d = np.zeros((frame_count, JOINT_COUNT, 2), dtype=np.float64)
    keypoints_3d = np.zeros((frame_count, JOINT_COUNT, 3), dtype=np.float64)
    scores = np.full((frame_count, JOINT_COUNT), 0.92, dtype=np.float64)
    for t in range(frame_count):
        for joint in range(JOINT_COUNT):
            keypoints_2d[t, joint, 0] = 20.0 + 0.3 * t + (joint % 5)
            keypoints_2d[t, joint, 1] = 16.0 + 0.2 * t + joint * 3.0
            keypoints_3d[t, joint] = (
                0.01 * joint,
                0.02 * t,
                0.03 * joint,
            )
    return keypoints_3d, keypoints_2d, scores


def test_select_coco17_keeps_body_joints_from_wholebody() -> None:
    """Whole-body 133-joint output maps to the 17 COCO body joints."""
    keypoints = np.arange(WHOLEBODY_COUNT * 2, dtype=np.float64).reshape(1, WHOLEBODY_COUNT, 2)
    scores = np.linspace(0.1, 0.9, WHOLEBODY_COUNT, dtype=np.float64).reshape(1, WHOLEBODY_COUNT)

    mapped, mapped_scores = select_coco17(keypoints, scores)

    assert mapped.shape == (1, JOINT_COUNT, 2)
    assert mapped_scores.shape == (1, JOINT_COUNT)
    np.testing.assert_array_equal(mapped, keypoints[:, :JOINT_COUNT])
    np.testing.assert_array_equal(mapped_scores, scores[:, :JOINT_COUNT])


def test_map_crop_keypoints_to_frame_adds_crop_origin() -> None:
    """Crop-local 2D joints are shifted by the crop box origin."""
    crop = _crop_box()
    local = np.array([[[10.0, 12.0], [15.0, 18.0]]], dtype=np.float64)

    mapped = map_crop_keypoints_to_frame(local, crop)

    np.testing.assert_allclose(mapped[0, 0], [50.0, 32.0])
    np.testing.assert_allclose(mapped[0, 1], [55.0, 38.0])


def test_extract_pose_in_roi_maps_crop_local_joints() -> None:
    """Pose runs on the crop ROI and stores full-frame 2D coordinates."""
    crop = _crop_box()
    frame = np.zeros((220, 200, 3), dtype=np.uint8)
    seen_shapes: list[tuple[int, ...]] = []

    def estimator(roi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seen_shapes.append(roi.shape)
        joints_3d = np.zeros((JOINT_COUNT, 3), dtype=np.float64)
        joints_2d = np.zeros((JOINT_COUNT, 2), dtype=np.float64)
        joints_2d[:, 0] = 10.0
        joints_2d[:, 1] = 12.0
        scores = np.full(JOINT_COUNT, 0.9, dtype=np.float64)
        return joints_3d, joints_2d, scores

    _, keypoints_2d, _ = extract_pose_in_roi([frame], [crop], estimator)

    assert seen_shapes == [(160, 80, 3)]
    np.testing.assert_allclose(keypoints_2d[0, 0], [50.0, 32.0])


def test_quality_flags_mark_missing_low_confidence_and_cropped_body() -> None:
    """Quality flags fire for missing joints, low confidence, and a clipped crop."""
    scores = np.full((4, JOINT_COUNT), 0.2, dtype=np.float64)
    crop = PersonBox(x1=0.0, y1=10.0, x2=80.0, y2=120.0)

    flags = pose_quality_flags(
        scores,
        [crop, crop, crop, crop],
        frame_width=128,
        frame_height=128,
    )

    assert "missing_joints" in flags
    assert "low_confidence" in flags
    assert "cropped_body" in flags


def test_fixture_pose_catalog_reloads_by_shot_id(tmp_path: Path) -> None:
    """A fixture pose saved through the pose catalog path reloads by shot_id."""
    keypoints_3d, crop_local_2d, scores = _crop_local_pose()
    crop = _crop_box()
    keypoints_2d = np.stack(
        [map_crop_keypoints_to_frame(crop_local_2d[t : t + 1], crop)[0] for t in range(8)],
        axis=0,
    )
    timestamps = np.arange(8, dtype=np.float64) / 30.0
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"

    record = save_pose_record(
        "shot-pose-001",
        keypoints_3d,
        keypoints_2d,
        scores,
        timestamps,
        source_type="broadcast",
        fps=30.0,
        crop_boxes=[crop] * 8,
        frame_width=200,
        frame_height=220,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    loaded = load_shot(
        "shot-pose-001",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )

    assert loaded.meta.shot_id == "shot-pose-001"
    assert loaded.meta.run_id == record.meta.run_id
    assert loaded.meta.schema_version == SCHEMA_VERSION
    assert loaded.meta.pipeline_version
    assert loaded.meta.git_sha
    assert loaded.meta.source_type == "broadcast"
    assert loaded.meta.fps == 30.0
    assert loaded.meta.model_ids.pose == "rtmw3d-x"
    assert loaded.meta.model_hashes.pose == ""
    assert loaded.keypoints_3d_smooth is not None
    assert loaded.keypoints_2d_smooth is not None
    np.testing.assert_allclose(loaded.keypoints_2d, keypoints_2d.astype(np.float32))
    np.testing.assert_allclose(
        loaded.keypoints_2d_smooth,
        smooth_joints(keypoints_2d).astype(np.float32),
    )
    meta = json.loads((loaded.record_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == loaded.meta.run_id
    assert (loaded.record_dir / "pose.npz").is_file()


def test_reprocess_pose_creates_new_run_id(tmp_path: Path) -> None:
    """Saving the same shot_id twice keeps the previous run and writes a new run_id."""
    keypoints_3d, keypoints_2d, scores = _crop_local_pose()
    timestamps = np.arange(8, dtype=np.float64) / 30.0
    crop = _crop_box()
    kwargs = dict(
        source_type="phone",
        fps=30.0,
        crop_boxes=[crop] * 8,
        frame_width=200,
        frame_height=220,
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )

    first = save_pose_record(
        "shot-pose-reprocess",
        keypoints_3d,
        keypoints_2d,
        scores,
        timestamps,
        **kwargs,
    )
    second = save_pose_record(
        "shot-pose-reprocess",
        keypoints_3d,
        keypoints_2d,
        scores,
        timestamps,
        **kwargs,
    )

    assert first.meta.run_id != second.meta.run_id
    assert first.record_dir.is_dir()
    assert second.record_dir.is_dir()
    loaded = load_shot(
        "shot-pose-reprocess",
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )
    assert loaded.meta.run_id == second.meta.run_id


def test_smoothed_fixture_pose_meets_qa_thresholds() -> None:
    """Smoothed fixture joints and scores meet pose coverage, confidence, and jump limits."""
    _, keypoints_2d, scores = _crop_local_pose(frame_count=16)
    rng = np.random.default_rng(1)
    noisy = keypoints_2d + rng.normal(0.0, 1.5, size=keypoints_2d.shape)
    smoothed = smooth_joints(noisy)

    coverage = pose_coverage(scores, min_score=DEFAULT_THRESHOLDS.min_joint_score)
    confidence = mean_confidence(scores)
    jump = max_joint_jump(smoothed)

    assert coverage >= DEFAULT_THRESHOLDS.min_pose_coverage
    assert confidence >= DEFAULT_THRESHOLDS.min_mean_confidence
    assert jump <= DEFAULT_THRESHOLDS.max_joint_jump
    assert jump < max_joint_jump(noisy)


def test_extract_pose_cli_skips_when_video_missing() -> None:
    """The pose CLI prints SKIP and exits 0 when the video path is missing."""
    result = subprocess.run(
        [
            sys.executable,
            "scripts/extract_pose.py",
            "--video",
            "data/raw/missing-clip.mp4",
            "--shot-id",
            "shot-skip",
            "--run-id",
            "run-skip",
            "--source-type",
            "broadcast",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == "SKIP"


def _solid_frames(count: int, size: int = 16) -> list[np.ndarray]:
    """Return distinct solid BGR frames for a tiny test clip."""
    frames: list[np.ndarray] = []
    for index in range(count):
        frame = np.zeros((size, size, 3), dtype=np.uint8)
        frame[:, :] = (10 + index * 20, 40, 80)
        frames.append(frame)
    return frames


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> None:
    """Write BGR frames to an mp4v clip."""
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_iter_video_frames_yields_short_clip_count_and_fps(tmp_path: Path) -> None:
    """Streaming decode reports the same frame count and fps as a short clip."""
    video_path = tmp_path / "short.mp4"
    _write_mp4(video_path, _solid_frames(4), fps=30.0)

    frames, fps = iter_video_frames(video_path)
    decoded = list(frames)

    assert fps == 30.0
    assert len(decoded) == 4
    assert decoded[0].shape == (16, 16, 3)


def test_probe_video_counts_frames_without_returning_them(tmp_path: Path) -> None:
    """probe_video returns count and fps so callers do not store decoded frames."""
    video_path = tmp_path / "short.mp4"
    _write_mp4(video_path, _solid_frames(4), fps=30.0)

    frame_count, fps = probe_video(video_path)

    assert frame_count == 4
    assert fps == 30.0


def test_probe_video_rejects_when_duration_exceeds_max_seconds(tmp_path: Path) -> None:
    """probe_video raises as soon as counted duration exceeds max_seconds."""
    video_path = tmp_path / "short.mp4"
    _write_mp4(video_path, _solid_frames(4), fps=30.0)

    with pytest.raises(ValueError, match="source video is longer than 0.05 seconds"):
        probe_video(video_path, max_seconds=0.05)

    video_path.unlink()


def test_read_video_frames_matches_iterator_frames_and_fps(tmp_path: Path) -> None:
    """read_video_frames still returns the same decoded frames and fps."""
    video_path = tmp_path / "short.mp4"
    source_frames = _solid_frames(4)
    _write_mp4(video_path, source_frames, fps=30.0)

    streamed, stream_fps = iter_video_frames(video_path)
    listed, list_fps = read_video_frames(video_path)

    assert stream_fps == list_fps == 30.0
    assert len(listed) == 4
    for streamed_frame, listed_frame in zip(streamed, listed, strict=True):
        np.testing.assert_array_equal(streamed_frame, listed_frame)


def test_iter_video_frames_releases_capture_when_iteration_stops_early(
    tmp_path: Path,
) -> None:
    """Stopping the frame iterator early still releases the capture."""
    video_path = tmp_path / "short.mp4"
    _write_mp4(video_path, _solid_frames(4), fps=30.0)

    frames, _fps = iter_video_frames(video_path)
    next(frames)
    frames.close()

    video_path.unlink()


def test_iter_video_frames_raises_when_unreadable(tmp_path: Path) -> None:
    """Unreadable paths raise FileNotFoundError."""
    missing = tmp_path / "missing.mp4"
    with pytest.raises(FileNotFoundError):
        iter_video_frames(missing)


def test_probe_video_raises_when_clip_has_no_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An opened clip that yields no frames raises ValueError mentioning no frames."""
    video_path = tmp_path / "blank.mp4"
    video_path.write_bytes(b"placeholder")

    class EmptyCapture:
        def isOpened(self) -> bool:
            return True

        def get(self, _prop: int) -> float:
            return 30.0

        def read(self) -> tuple[bool, None]:
            return False, None

        def release(self) -> None:
            return None

    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: EmptyCapture())
    with pytest.raises(ValueError, match="no frames"):
        probe_video(video_path)


def test_inspect_video_timing_rejects_empty_unreadable_and_overlong_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cheap timing rejects empty, unreadable, and over-40-minute clips."""
    empty_path = tmp_path / "empty.mp4"
    empty_path.write_bytes(b"")
    with pytest.raises((FileNotFoundError, ValueError)):
        inspect_video_timing(empty_path, max_seconds=2400)

    unreadable = tmp_path / "missing.mp4"
    with pytest.raises((FileNotFoundError, ValueError)):
        inspect_video_timing(unreadable, max_seconds=2400)

    video_path = tmp_path / "short.mp4"
    _write_mp4(video_path, _solid_frames(4), fps=30.0)
    with pytest.raises(ValueError, match="source video is longer than 0.05 seconds"):
        inspect_video_timing(video_path, max_seconds=0.05)

    real_capture = cv2.VideoCapture

    class ZeroCountCapture:
        def __init__(self, path: str) -> None:
            self._inner = real_capture(path)

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 0.0
            return float(self._inner.get(prop))

        def read(self) -> tuple[bool, np.ndarray | None]:
            return self._inner.read()

        def set(self, prop: int, value: float) -> bool:
            return bool(self._inner.set(prop, value))

        def release(self) -> None:
            self._inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", ZeroCountCapture)
    with pytest.raises(ValueError, match="source video is longer than 0.05 seconds"):
        inspect_video_timing(video_path, max_seconds=0.05)


def test_inspect_video_timing_reads_metadata_without_full_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trustworthy metadata lets cheap timing skip a full-file decode."""
    video_path = tmp_path / "short.mp4"
    _write_mp4(video_path, _solid_frames(4), fps=30.0)

    def fail_probe(*_args: object, **_kwargs: object) -> tuple[int, float]:
        raise AssertionError("cheap timing must not full-decode when metadata is trustworthy")

    monkeypatch.setattr("hoop_vision.pose.extract.probe_video", fail_probe)
    frame_count, fps = inspect_video_timing(video_path, max_seconds=2400)
    assert frame_count == 4
    assert fps == 30.0


def test_inspect_video_timing_probes_when_metadata_duration_exceeds_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over-counted metadata duration falls back to the decoded count."""
    video_path = tmp_path / "short.mp4"
    _write_mp4(video_path, _solid_frames(4), fps=30.0)
    real_capture = cv2.VideoCapture

    class OverCountCapture:
        def __init__(self, path: str) -> None:
            self._inner = real_capture(path)

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(int(2400 * 30) + 10)
            return float(self._inner.get(prop))

        def read(self) -> tuple[bool, np.ndarray | None]:
            return self._inner.read()

        def set(self, prop: int, value: float) -> bool:
            return bool(self._inner.set(prop, value))

        def release(self) -> None:
            self._inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", OverCountCapture)
    frame_count, fps = inspect_video_timing(video_path, max_seconds=2400)
    assert frame_count == 4
    assert fps == 30.0


def test_iter_video_frame_range_matches_skip_from_zero(tmp_path: Path) -> None:
    """A seeked interior range yields the same frames as skipping from frame 0."""
    video_path = tmp_path / "short.mp4"
    source_frames = _solid_frames(8)
    _write_mp4(video_path, source_frames, fps=30.0)

    decoded, _fps = iter_video_frames(video_path)
    expected = list(decoded)[2:6]
    ranged = list(iter_video_frame_range(video_path, 2, 5))

    assert len(ranged) == 4
    for expected_frame, ranged_frame in zip(expected, ranged, strict=True):
        np.testing.assert_array_equal(ranged_frame, expected_frame)


def test_iter_video_frame_range_falls_back_when_seek_lands_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrong CAP_PROP_POS_FRAMES landings fall back to skip-from-zero."""
    video_path = tmp_path / "short.mp4"
    _write_mp4(video_path, _solid_frames(8), fps=30.0)
    decoded, _fps = iter_video_frames(video_path)
    expected = list(decoded)[3:7]
    real_capture = cv2.VideoCapture

    class StuckSeekCapture:
        def __init__(self, path: str) -> None:
            self._inner = real_capture(path)
            self._seek_requested = False

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_POS_FRAMES and self._seek_requested:
                return 0.0
            return float(self._inner.get(prop))

        def set(self, prop: int, value: float) -> bool:
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self._seek_requested = True
                return True
            return bool(self._inner.set(prop, value))

        def read(self) -> tuple[bool, np.ndarray | None]:
            return self._inner.read()

        def release(self) -> None:
            self._inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", StuckSeekCapture)
    ranged = list(iter_video_frame_range(video_path, 3, 6))
    assert len(ranged) == 4
    for expected_frame, ranged_frame in zip(expected, ranged, strict=True):
        np.testing.assert_array_equal(ranged_frame, expected_frame)


def test_probe_video_raises_when_fps_is_not_positive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clip with fps <= 0 raises ValueError mentioning fps must be positive."""
    video_path = tmp_path / "badfps.mp4"
    _write_mp4(video_path, _solid_frames(1), fps=30.0)
    real_capture = cv2.VideoCapture

    class ZeroFpsCapture:
        def __init__(self, path: str) -> None:
            self._inner = real_capture(path)

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FPS:
                return 0.0
            return float(self._inner.get(prop))

        def read(self) -> tuple[bool, np.ndarray | None]:
            return self._inner.read()

        def release(self) -> None:
            self._inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", ZeroFpsCapture)
    with pytest.raises(ValueError, match="fps must be positive"):
        probe_video(video_path)


def test_extract_pose_cli_skips_when_weights_missing(tmp_path: Path) -> None:
    """The pose CLI prints SKIP and exits 0 when RTMW3D-X weights are missing."""
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"")
    result = subprocess.run(
        [
            sys.executable,
            "scripts/extract_pose.py",
            "--video",
            str(video_path),
            "--shot-id",
            "shot-skip",
            "--run-id",
            "run-skip",
            "--source-type",
            "phone",
            "--model-root",
            str(tmp_path / "models"),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == "SKIP"


def test_run_pose_extraction_streams_without_read_video_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pose extraction streams crop.json frames instead of loading the clip."""
    from hoop_vision.ingest.crop import save_crop_sidecar
    from hoop_vision.pose.extract import run_pose_extraction

    video_path = tmp_path / "clip.mp4"
    frames = _solid_frames(4, size=32)
    _write_mp4(video_path, frames, fps=30.0)
    crop = PersonBox(x1=1.0, y1=1.0, x2=31.0, y2=31.0)
    processed_root = tmp_path / "processed"
    save_crop_sidecar(
        "shot-stream",
        "run-crop",
        [crop] * 4,
        [crop] * 4,
        frame_width=32,
        frame_height=32,
        processed_root=processed_root,
    )
    weights = tmp_path / "rtmw3d-x.onnx"
    weights.write_bytes(b"pose-weights")

    def fail_read(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("production path must not call read_video_frames")

    monkeypatch.setattr("hoop_vision.pose.extract.read_video_frames", fail_read)
    monkeypatch.setattr("hoop_vision.pose.extract.load_rtmw3d", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        "hoop_vision.pose.extract.pose_weights_path", lambda *_args, **_kwargs: weights
    )
    monkeypatch.setattr(
        "hoop_vision.pose.extract.estimate_crop_pose",
        lambda _model, _crop: (
            np.zeros((JOINT_COUNT, 3), dtype=np.float32),
            np.zeros((JOINT_COUNT, 2), dtype=np.float32),
            np.full(JOINT_COUNT, 0.95, dtype=np.float32),
        ),
    )

    record = run_pose_extraction(
        video_path,
        "shot-stream",
        "run-crop",
        source_type="phone",
        processed_root=processed_root,
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )

    assert record.meta.shot_id == "shot-stream"
    assert record.keypoints_2d.shape[0] == 4
    assert (record.record_dir / "overlay.mp4").is_file()
