"""ROI pose mapping, catalog writes, quality flags, and pose QA."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from hoop_vision.data import load_shot
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.pose.extract import (
    extract_pose_in_roi,
    map_crop_keypoints_to_frame,
    pose_quality_flags,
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
