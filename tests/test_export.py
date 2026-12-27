"""Query, tensor load, batch, and split-manifest export for later DL."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from hoop_vision.data.export import (
    as_torch,
    export_split_manifest,
    load_batch,
    load_shot_tensors,
    query_records,
)
from hoop_vision.data.records import save_shot


def _fixture_pose(frame_count: int = 4, joint_count: int = 17) -> dict[str, np.ndarray]:
    """Return small COCO-shaped pose arrays for export tests."""
    rng = np.random.default_rng(0)
    timestamps = np.arange(frame_count, dtype=np.float32) / 30.0
    return {
        "keypoints_3d": rng.normal(size=(frame_count, joint_count, 3)).astype(np.float32),
        "keypoints_2d": rng.normal(size=(frame_count, joint_count, 2)).astype(np.float32),
        "scores": rng.random(size=(frame_count, joint_count)).astype(np.float32),
        "timestamps": timestamps,
    }


def _save_fixture(
    tmp_path: Path,
    shot_id: str,
    *,
    player_name: str | None = "Stephen Curry",
    source_type: str = "broadcast",
    quality_flags: list[str] | None = None,
    labels: dict[str, str] | None = None,
    frame_count: int = 4,
) -> tuple[Path, Path]:
    pose = _fixture_pose(frame_count=frame_count)
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    save_shot(
        shot_id,
        pose["keypoints_3d"],
        pose["keypoints_2d"],
        pose["scores"],
        pose["timestamps"],
        source_type=source_type,
        fps=30.0,
        player_name=player_name,
        quality_flags=["ok"] if quality_flags is None else quality_flags,
        labels=labels
        if labels is not None
        else {
            "player_id": "curry",
            "shot_type": "three",
            "make_miss": "make",
            "camera_view": "sideline",
        },
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    return processed_root, catalog_path


def test_query_records_filters_by_source_type_and_player_name(tmp_path: Path) -> None:
    """query_records keeps rows matching player_name and source_type."""
    processed_root, catalog_path = _save_fixture(
        tmp_path, "shot-curry-broadcast", player_name="Stephen Curry", source_type="broadcast"
    )
    _save_fixture(
        tmp_path, "shot-klay-broadcast", player_name="Klay Thompson", source_type="broadcast"
    )
    _save_fixture(tmp_path, "shot-curry-phone", player_name="Stephen Curry", source_type="phone")

    rows = query_records(
        player_name="Stephen Curry",
        source_type="broadcast",
        catalog_path=catalog_path,
        processed_root=processed_root,
    )
    assert [row.shot_id for row in rows] == ["shot-curry-broadcast"]


def test_query_records_filters_by_camera_view_label(tmp_path: Path) -> None:
    """query_records keeps rows whose camera_view label matches."""
    processed_root, catalog_path = _save_fixture(
        tmp_path,
        "shot-sideline",
        labels={"camera_view": "sideline", "player_id": "curry"},
    )
    _save_fixture(
        tmp_path,
        "shot-frontal",
        labels={"camera_view": "frontal", "player_id": "curry"},
    )

    rows = query_records(
        camera_view="sideline",
        catalog_path=catalog_path,
        processed_root=processed_root,
    )
    assert [row.shot_id for row in rows] == ["shot-sideline"]


def test_query_records_excludes_low_confidence_when_requested(tmp_path: Path) -> None:
    """Quality filter drops a low_confidence row when exclusion is requested."""
    processed_root, catalog_path = _save_fixture(tmp_path, "shot-clean", quality_flags=["ok"])
    _save_fixture(tmp_path, "shot-low", quality_flags=["low_confidence"])

    rows = query_records(
        exclude_quality_flags=["low_confidence"],
        catalog_path=catalog_path,
        processed_root=processed_root,
    )
    assert [row.shot_id for row in rows] == ["shot-clean"]

    flagged = query_records(
        require_quality_flags=["low_confidence"],
        catalog_path=catalog_path,
        processed_root=processed_root,
    )
    assert [row.shot_id for row in flagged] == ["shot-low"]


def test_load_shot_tensors_have_documented_shapes(tmp_path: Path) -> None:
    """Loaded tensors are float32 with shapes [T,17,3], [T,17,2], [T,17], [T]."""
    processed_root, catalog_path = _save_fixture(tmp_path, "shot-tensors", frame_count=5)
    tensors = load_shot_tensors(
        "shot-tensors",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )

    assert tensors.keypoints_3d.shape == (5, 17, 3)
    assert tensors.keypoints_2d.shape == (5, 17, 2)
    assert tensors.scores.shape == (5, 17)
    assert tensors.timestamps.shape == (5,)
    assert tensors.keypoints_3d.dtype == np.float32
    assert tensors.keypoints_2d.dtype == np.float32
    assert tensors.scores.dtype == np.float32
    assert tensors.timestamps.dtype == np.float32
    assert tensors.keypoints_3d_raw.shape == (5, 17, 3)
    assert tensors.keypoints_2d_raw.shape == (5, 17, 2)


def test_load_shot_tensors_prefers_smoothed_arrays(tmp_path: Path) -> None:
    """Preferred keypoints use smoothed arrays when present and still return raw."""
    pose = _fixture_pose(frame_count=4)
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    smooth_3d = pose["keypoints_3d"] + 0.5
    smooth_2d = pose["keypoints_2d"] + 0.5
    save_shot(
        "shot-smooth-export",
        pose["keypoints_3d"],
        pose["keypoints_2d"],
        pose["scores"],
        pose["timestamps"],
        source_type="broadcast",
        fps=30.0,
        keypoints_3d_smooth=smooth_3d,
        keypoints_2d_smooth=smooth_2d,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )

    tensors = load_shot_tensors(
        "shot-smooth-export",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    np.testing.assert_allclose(tensors.keypoints_3d, smooth_3d.astype(np.float32))
    np.testing.assert_allclose(tensors.keypoints_2d, smooth_2d.astype(np.float32))
    np.testing.assert_allclose(tensors.keypoints_3d_raw, pose["keypoints_3d"])
    np.testing.assert_allclose(tensors.keypoints_2d_raw, pose["keypoints_2d"])


def test_load_batch_returns_two_unpadded_shots(tmp_path: Path) -> None:
    """load_batch returns one tensor object per shot and allows variable T."""
    processed_root, catalog_path = _save_fixture(tmp_path, "shot-batch-a", frame_count=4)
    _save_fixture(tmp_path, "shot-batch-b", frame_count=6)

    batch = load_batch(
        ["shot-batch-a", "shot-batch-b"],
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    assert len(batch) == 2
    assert batch[0].shot_id == "shot-batch-a"
    assert batch[1].shot_id == "shot-batch-b"
    assert batch[0].keypoints_3d.shape == (4, 17, 3)
    assert batch[1].keypoints_3d.shape == (6, 17, 3)


def test_as_torch_converts_batch_item_arrays(tmp_path: Path) -> None:
    """as_torch returns torch tensors with the same documented shapes."""
    processed_root, catalog_path = _save_fixture(tmp_path, "shot-torch", frame_count=4)
    item = load_shot_tensors(
        "shot-torch",
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    converted = as_torch(item)
    assert isinstance(converted["keypoints_3d"], torch.Tensor)
    assert tuple(converted["keypoints_3d"].shape) == (4, 17, 3)
    assert tuple(converted["keypoints_2d"].shape) == (4, 17, 2)
    assert tuple(converted["scores"].shape) == (4, 17)
    assert tuple(converted["timestamps"].shape) == (4,)


def test_export_split_manifest_lists_shots_without_copying_videos(tmp_path: Path) -> None:
    """Split manifest JSON lists shot ids and does not copy video files."""
    processed_root, catalog_path = _save_fixture(tmp_path, "shot-split-a")
    _save_fixture(tmp_path, "shot-split-b")
    video_path = processed_root / "shot-split-a" / "clip.mp4"
    video_path.write_bytes(b"fake-video")

    manifest_path = tmp_path / "splits" / "train.json"
    export_split_manifest(
        manifest_path,
        ["shot-split-a", "shot-split-b"],
        "train",
        catalog_path=catalog_path,
        processed_root=processed_root,
    )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["split_name"] == "train"
    shot_ids = [entry["shot_id"] for entry in payload["shots"]]
    assert shot_ids == ["shot-split-a", "shot-split-b"]
    for entry in payload["shots"]:
        assert entry["run_id"]
        assert entry["record_dir"]
        assert "labels" in entry
    copied_videos = list(manifest_path.parent.rglob("*.mp4"))
    assert copied_videos == []
    assert video_path.is_file()
