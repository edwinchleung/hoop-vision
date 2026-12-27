"""Shot record files, SQLite catalog, and loader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hoop_vision.data import ShotRecord, UnsupportedSchemaError, list_shots, load_shot, save_shot
from hoop_vision.versioning import SCHEMA_VERSION


def _fixture_pose(frame_count: int = 4, joint_count: int = 17) -> dict[str, np.ndarray]:
    """Return small COCO-shaped pose arrays for catalog tests."""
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
    shot_id: str = "shot-curry-001",
    player_name: str | None = "Stephen Curry",
    source_type: str = "broadcast",
) -> ShotRecord:
    pose = _fixture_pose()
    return save_shot(
        shot_id,
        pose["keypoints_3d"],
        pose["keypoints_2d"],
        pose["scores"],
        pose["timestamps"],
        source_type=source_type,
        fps=30.0,
        player_name=player_name,
        camera_notes="sideline",
        model_ids={"detector": "", "pose": ""},
        model_hashes={"detector": "", "pose": ""},
        quality_flags=["ok"],
        labels={"player_id": "curry", "shot_type": "three", "make_miss": "make"},
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )


def test_save_shot_writes_versioned_record_files(tmp_path: Path) -> None:
    """save_shot writes meta.json, pose.npz, and shot.json under shot_id/run_id."""
    record = _save_fixture(tmp_path)
    run_dir = tmp_path / "processed" / record.meta.shot_id / record.meta.run_id

    assert run_dir.is_dir()
    assert (run_dir / "meta.json").is_file()
    assert (run_dir / "pose.npz").is_file()
    assert (run_dir / "shot.json").is_file()

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["shot_id"] == "shot-curry-001"
    assert meta["run_id"] == record.meta.run_id
    assert meta["source_type"] == "broadcast"
    assert meta["player_name"] == "Stephen Curry"
    assert meta["fps"] == 30.0
    assert meta["frame_count"] == 4
    assert meta["camera_notes"] == "sideline"
    assert meta["model_ids"] == {"detector": "", "pose": ""}
    assert meta["model_hashes"] == {"detector": "", "pose": ""}
    assert meta["quality_flags"] == ["ok"]
    assert meta["labels"]["player_id"] == "curry"
    assert isinstance(meta["pipeline_version"], str) and meta["pipeline_version"]
    assert isinstance(meta["git_sha"], str) and meta["git_sha"]
    assert isinstance(meta["git_dirty"], bool)
    assert isinstance(meta["created_at"], str) and meta["created_at"]

    with np.load(run_dir / "pose.npz") as pose:
        assert pose["keypoints_3d"].shape == (4, 17, 3)
        assert pose["keypoints_2d"].shape == (4, 17, 2)
        assert pose["scores"].shape == (4, 17)
        assert pose["timestamps"].shape == (4,)
        assert pose["keypoints_3d"].dtype == np.float32
        assert pose["keypoints_2d"].dtype == np.float32
        assert pose["scores"].dtype == np.float32
        assert pose["timestamps"].dtype == np.float32

    shot = json.loads((run_dir / "shot.json").read_text(encoding="utf-8"))
    assert set(shot) >= {"phases", "base_features", "upper_features", "match"}


def test_list_shots_queries_catalog(tmp_path: Path) -> None:
    """Catalog lists saved shots and filters by player_name."""
    first = _save_fixture(tmp_path, shot_id="shot-a", player_name="Stephen Curry")
    _save_fixture(tmp_path, shot_id="shot-b", player_name="Klay Thompson")
    catalog_path = tmp_path / "catalog" / "shots.sqlite"

    rows = list_shots(catalog_path=catalog_path)
    shot_ids = {row.shot_id for row in rows}
    assert shot_ids == {"shot-a", "shot-b"}

    curry_rows = list_shots(player_name="Stephen Curry", catalog_path=catalog_path)
    assert len(curry_rows) == 1
    assert curry_rows[0].shot_id == "shot-a"
    assert curry_rows[0].run_id == first.meta.run_id
    assert curry_rows[0].source_type == "broadcast"

    broadcast_rows = list_shots(source_type="broadcast", catalog_path=catalog_path)
    assert {row.shot_id for row in broadcast_rows} == {"shot-a", "shot-b"}
    phone_rows = list_shots(source_type="phone", catalog_path=catalog_path)
    assert phone_rows == []


def test_load_shot_reloads_saved_record(tmp_path: Path) -> None:
    """load_shot returns the same arrays and metadata that were saved."""
    pose = _fixture_pose()
    saved = save_shot(
        "shot-reload",
        pose["keypoints_3d"],
        pose["keypoints_2d"],
        pose["scores"],
        pose["timestamps"],
        source_type="phone",
        fps=60.0,
        player_name=None,
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )

    loaded = load_shot(
        "shot-reload",
        saved.meta.run_id,
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )

    assert loaded.meta.shot_id == "shot-reload"
    assert loaded.meta.run_id == saved.meta.run_id
    assert loaded.meta.source_type == "phone"
    assert loaded.meta.player_name is None
    assert loaded.meta.fps == 60.0
    np.testing.assert_array_equal(loaded.keypoints_3d, pose["keypoints_3d"])
    np.testing.assert_array_equal(loaded.keypoints_2d, pose["keypoints_2d"])
    np.testing.assert_array_equal(loaded.scores, pose["scores"])
    np.testing.assert_array_equal(loaded.timestamps, pose["timestamps"])
    assert loaded.shot.phases == {}
    assert loaded.record_dir == tmp_path / "processed" / "shot-reload" / saved.meta.run_id


def test_load_shot_without_run_id_returns_latest_run(tmp_path: Path) -> None:
    """Omitting run_id loads the newest catalog run for that shot_id."""
    first = _save_fixture(tmp_path, shot_id="shot-latest")
    second = _save_fixture(tmp_path, shot_id="shot-latest")
    assert first.meta.run_id != second.meta.run_id

    loaded = load_shot(
        "shot-latest",
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )
    assert loaded.meta.run_id == second.meta.run_id


def test_reprocess_keeps_previous_run_directory(tmp_path: Path) -> None:
    """A new run_id for the same shot_id leaves the earlier directory in place."""
    first = _save_fixture(tmp_path, shot_id="shot-reprocess")
    first_dir = tmp_path / "processed" / "shot-reprocess" / first.meta.run_id
    first_meta = (first_dir / "meta.json").read_text(encoding="utf-8")

    second = _save_fixture(tmp_path, shot_id="shot-reprocess")
    second_dir = tmp_path / "processed" / "shot-reprocess" / second.meta.run_id

    assert first.meta.run_id != second.meta.run_id
    assert first_dir.is_dir()
    assert second_dir.is_dir()
    assert (first_dir / "meta.json").read_text(encoding="utf-8") == first_meta
    assert (first_dir / "pose.npz").is_file()

    rows = list_shots(shot_id="shot-reprocess", catalog_path=tmp_path / "catalog" / "shots.sqlite")
    assert {row.run_id for row in rows} == {first.meta.run_id, second.meta.run_id}


def test_save_shot_writes_optional_smoothed_arrays(tmp_path: Path) -> None:
    """Optional smoothed pose arrays round-trip through pose.npz."""
    pose = _fixture_pose()
    smooth_3d = pose["keypoints_3d"] + 0.1
    smooth_2d = pose["keypoints_2d"] + 0.1
    saved = save_shot(
        "shot-smooth",
        pose["keypoints_3d"],
        pose["keypoints_2d"],
        pose["scores"],
        pose["timestamps"],
        source_type="broadcast",
        fps=30.0,
        keypoints_3d_smooth=smooth_3d,
        keypoints_2d_smooth=smooth_2d,
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )

    loaded = load_shot(
        "shot-smooth",
        saved.meta.run_id,
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )
    assert loaded.keypoints_3d_smooth is not None
    assert loaded.keypoints_2d_smooth is not None
    np.testing.assert_allclose(loaded.keypoints_3d_smooth, smooth_3d.astype(np.float32))
    np.testing.assert_allclose(loaded.keypoints_2d_smooth, smooth_2d.astype(np.float32))


def test_load_shot_rejects_future_schema_version(tmp_path: Path) -> None:
    """Loader raises when meta.json schema_version is newer than SCHEMA_VERSION."""
    saved = _save_fixture(tmp_path, shot_id="shot-future")
    meta_path = (
        tmp_path / "processed" / "shot-future" / saved.meta.run_id / "meta.json"
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["schema_version"] = SCHEMA_VERSION + 1
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(UnsupportedSchemaError, match="schema_version"):
        load_shot(
            "shot-future",
            saved.meta.run_id,
            processed_root=tmp_path / "processed",
            catalog_path=tmp_path / "catalog" / "shots.sqlite",
        )


@pytest.mark.parametrize(
    "missing_key",
    ["git_sha", "model_ids", "quality_flags", "labels", "player_name"],
)
def test_load_shot_rejects_missing_required_meta_fields(
    tmp_path: Path, missing_key: str
) -> None:
    """Loader raises when a locked meta.json field is absent."""
    saved = _save_fixture(tmp_path, shot_id="shot-missing-meta")
    meta_path = (
        tmp_path / "processed" / "shot-missing-meta" / saved.meta.run_id / "meta.json"
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta[missing_key]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match=missing_key):
        load_shot(
            "shot-missing-meta",
            saved.meta.run_id,
            processed_root=tmp_path / "processed",
            catalog_path=tmp_path / "catalog" / "shots.sqlite",
        )


def test_load_shot_rejects_invalid_pose_shapes(tmp_path: Path) -> None:
    """Loader raises when pose.npz arrays do not match the locked shapes."""
    saved = _save_fixture(tmp_path, shot_id="shot-bad-pose")
    pose_path = tmp_path / "processed" / "shot-bad-pose" / saved.meta.run_id / "pose.npz"
    with np.load(pose_path) as archive:
        arrays = {key: np.array(archive[key]) for key in archive.files}
    arrays["keypoints_3d"] = arrays["keypoints_3d"][:, :, :2]
    np.savez(pose_path, **arrays)

    with pytest.raises(ValueError, match="keypoints_3d"):
        load_shot(
            "shot-bad-pose",
            saved.meta.run_id,
            processed_root=tmp_path / "processed",
            catalog_path=tmp_path / "catalog" / "shots.sqlite",
        )
