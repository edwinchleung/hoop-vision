"""Library manifest loading and index builds from processed clips."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from hoop_vision.data import load_shot, save_shot
from hoop_vision.match.library import load_library
from hoop_vision.shot import analyze_shot, write_shot_features

REPO_ROOT = Path(__file__).resolve().parents[1]
JOINT_COUNT = 17
FRAME_COUNT = 20


def _write_manifest(path: Path, players: list[dict[str, str]]) -> None:
    path.write_text(json.dumps({"players": players}, indent=2) + "\n", encoding="utf-8")


def _jumpshot_joints() -> np.ndarray:
    joints = np.zeros((FRAME_COUNT, JOINT_COUNT, 2), dtype=np.float32)
    for t in range(FRAME_COUNT):
        joints[t, 5] = (40.0, 50.0)
        joints[t, 6] = (80.0, 50.0)
        joints[t, 8] = (85.0, 80.0)
        joints[t, 10] = (90.0, 95.0 - 3.0 * t)
        joints[t, 11] = (48.0, 100.0)
        joints[t, 12] = (72.0, 100.0)
        joints[t, 13] = (48.0 - (8.0 if t == 4 else 0.0), 140.0 + (10.0 if t == 4 else 0.0))
        joints[t, 14] = (72.0 + (8.0 if t == 4 else 0.0), 140.0 + (10.0 if t == 4 else 0.0))
        joints[t, 15] = (40.0, 180.0)
        joints[t, 16] = (80.0, 180.0)
        if t >= 10:
            joints[t, 10] = (90.0, 20.0)
    joints[10, 10] = (90.0, 28.0)
    return joints


def _save_analyzed_clip(
    tmp_path: Path,
    shot_id: str,
    player_id: str,
    player_name: str,
):
    return _save_analyzed_clip_at(
        tmp_path / "processed",
        tmp_path / "catalog" / "shots.sqlite",
        shot_id,
        player_id,
        player_name,
    )


def _stub_library_clip_pose(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub pose extraction and hashes at hoop_vision.match.build."""

    def fake_extract_clip_pose(
        _video_path: Path,
        _source_type: str,
        **_kwargs: object,
    ) -> tuple[dict[str, np.ndarray], float, tuple[str, ...], None]:
        keypoints_3d = np.zeros((FRAME_COUNT, JOINT_COUNT, 3), dtype=np.float32)
        keypoints_2d = _jumpshot_joints()
        keypoints_3d[:, :, :2] = keypoints_2d
        scores = np.full((FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32)
        timestamps = np.arange(FRAME_COUNT, dtype=np.float32) / 30.0
        pose = {
            "keypoints_3d": keypoints_3d,
            "keypoints_2d": keypoints_2d,
            "scores": scores,
            "timestamps": timestamps,
            "keypoints_3d_smooth": keypoints_3d.copy(),
            "keypoints_2d_smooth": keypoints_2d.copy(),
        }
        return pose, 30.0, (), None

    monkeypatch.setattr("hoop_vision.match.build.extract_clip_pose", fake_extract_clip_pose)
    monkeypatch.setattr(
        "hoop_vision.match.build.model_weight_hashes",
        lambda *_args, **_kwargs: {"detector": "det-hash", "pose": "pose-hash"},
    )


def _load_build_library_cli():
    """Load scripts/build_library.py as a module for thin CLI tests."""
    script_path = REPO_ROOT / "scripts" / "build_library.py"
    spec = importlib.util.spec_from_file_location("build_library_cli", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _save_analyzed_clip_at(
    processed_root: Path,
    catalog_path: Path,
    shot_id: str,
    player_id: str,
    player_name: str,
):
    joints = _jumpshot_joints()
    keypoints_3d = np.zeros((FRAME_COUNT, JOINT_COUNT, 3), dtype=np.float32)
    keypoints_3d[:, :, :2] = joints
    scores = np.full((FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32)
    timestamps = np.arange(FRAME_COUNT, dtype=np.float32) / 30.0
    record = save_shot(
        shot_id,
        keypoints_3d,
        joints,
        scores,
        timestamps,
        source_type="phone",
        fps=30.0,
        player_name=player_name,
        labels={"player_id": player_id},
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    write_shot_features(record.record_dir, analyze_shot(record))
    return load_shot(
        shot_id,
        record.meta.run_id,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )


def test_load_manifest_defaults_shot_id_from_clip_stem(tmp_path: Path) -> None:
    """Manifest clips without shot_id use the clip filename stem."""
    from hoop_vision.match.build import load_library_manifest

    manifest = tmp_path / "manifest.json"
    _write_manifest(
        manifest,
        [
            {
                "player_id": "plos_s001",
                "player_name": "PLOS above-head shooter",
                "clip": "plos-s001.mp4",
            }
        ],
    )

    clips = load_library_manifest(manifest)

    assert len(clips) == 1
    assert clips[0].player_id == "plos_s001"
    assert clips[0].shot_id == "plos-s001"
    assert clips[0].source_type == "phone"
    assert clips[0].shooting_side == "right"


def test_load_manifest_requires_player_id(tmp_path: Path) -> None:
    """A manifest player without player_id raises ValueError."""
    from hoop_vision.match.build import load_library_manifest

    manifest = tmp_path / "manifest.json"
    _write_manifest(
        manifest,
        [{"player_name": "PLOS above-head shooter", "clip": "plos-s001.mp4"}],
    )

    with pytest.raises(ValueError, match="player_id"):
        load_library_manifest(manifest)


def test_build_library_writes_index_from_manifest_clips(tmp_path: Path) -> None:
    """Builder writes one library signature per manifest player."""
    from hoop_vision.match.build import LibraryClip, build_library

    library_root = tmp_path / "library"
    library_root.mkdir()
    (library_root / "alpha.mp4").write_bytes(b"clip-a")
    (library_root / "beta.mp4").write_bytes(b"clip-b")
    manifest = library_root / "manifest.json"
    _write_manifest(
        manifest,
        [
            {
                "player_id": "alpha",
                "player_name": "Alpha shooter",
                "clip": "alpha.mp4",
            },
            {
                "player_id": "beta",
                "player_name": "Beta shooter",
                "clip": "beta.mp4",
            },
        ],
    )

    def process_clip(clip: LibraryClip):
        return _save_analyzed_clip(tmp_path, clip.shot_id, clip.player_id, clip.player_name)

    index_path = build_library(
        library_root,
        manifest,
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
        process_clip=process_clip,
    )

    players = load_library(library_root)
    assert index_path == library_root / "library.json"
    assert [player.player_id for player in players] == ["alpha", "beta"]
    assert players[0].player_name == "Alpha shooter"
    assert players[0].base_features
    assert players[1].upper_features


def test_build_library_honors_hoop_data_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Builder defaults processed, catalog, and library roots from HOOP_DATA_ROOT."""
    from hoop_vision.data.paths import (
        resolve_builder_roots,
        resolve_data_roots,
        resolve_library_root,
    )
    from hoop_vision.match.build import LibraryClip, build_library

    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    library_root = tmp_path / "library"
    assert resolve_library_root() == library_root
    assert resolve_data_roots() == (tmp_path / "processed", tmp_path / "catalog" / "shots.sqlite")

    library_root.mkdir()
    (library_root / "clip.mp4").write_bytes(b"clip")
    manifest = library_root / "manifest.json"
    _write_manifest(
        manifest,
        [
            {
                "player_id": "alpha",
                "player_name": "Alpha shooter",
                "clip": "clip.mp4",
            }
        ],
    )

    captured_roots: list[tuple[Path, Path]] = []

    def process_clip(clip: LibraryClip):
        processed_root, catalog_path = resolve_builder_roots()
        captured_roots.append((processed_root, catalog_path))
        return _save_analyzed_clip_at(
            processed_root,
            catalog_path,
            clip.shot_id,
            clip.player_id,
            clip.player_name,
        )

    index_path = build_library(library_root, manifest, process_clip=process_clip)

    assert captured_roots == [(tmp_path / "processed", tmp_path / "catalog" / "shots.sqlite")]
    assert index_path == library_root / "library.json"
    assert index_path.is_file()
    assert (tmp_path / "catalog" / "shots.sqlite").is_file()


def test_process_library_clip_resolves_hoop_data_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """process_library_clip writes under HOOP_DATA_ROOT when roots are omitted."""
    from hoop_vision.ingest.phone import PersonBox
    from hoop_vision.match.build import LibraryClip, process_library_clip

    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("HOOP_MODEL_ROOT", str(tmp_path / "missing-models"))
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"clip")
    clip = LibraryClip(
        player_id="alpha",
        player_name="Alpha shooter",
        clip="clip.mp4",
        shot_id="clip",
        source_type="phone",
        shooting_side="right",
    )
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
        keypoints_2d = _jumpshot_joints()
        keypoints_3d[:, :, :2] = keypoints_2d
        scores = np.full((FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32)
        return keypoints_3d, keypoints_2d, scores

    monkeypatch.setattr("hoop_vision.pose.clip.extract_pose_in_roi", fake_pose)
    monkeypatch.setattr(
        "hoop_vision.match.build.model_weight_hashes",
        lambda *_args, **_kwargs: {"detector": "d", "pose": "p"},
    )

    record = process_library_clip(clip, video_path)

    assert record.record_dir.is_relative_to(tmp_path / "processed")
    assert (tmp_path / "catalog" / "shots.sqlite").is_file()


def test_process_library_clip_stamps_metadata_features_and_new_run_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """process_library_clip catalogs labels, player name, features, and new runs."""
    from hoop_vision.match.build import LibraryClip, process_library_clip

    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    video_path = tmp_path / "tiny.mp4"
    video_path.write_bytes(b"not-a-real-video")
    clip = LibraryClip(
        player_id="curry",
        player_name="Stephen Curry",
        clip="tiny.mp4",
        shot_id="tiny",
        source_type="phone",
        shooting_side="right",
    )
    _stub_library_clip_pose(monkeypatch)

    first = process_library_clip(
        clip,
        video_path,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    second = process_library_clip(
        clip,
        video_path,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )

    assert first.meta.run_id != second.meta.run_id
    assert first.meta.labels["player_id"] == "curry"
    assert first.meta.player_name == "Stephen Curry"
    assert second.meta.labels["player_id"] == "curry"
    assert first.shot.base_features["hip_drop"] is not None
    assert first.shot.upper_features["release_angle"] is not None
    assert "knee_flexion_curve" in first.shot.base_features
    assert "wrist_path_timing" in first.shot.upper_features


def test_build_library_cli_writes_index_and_prints_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """build_library.py parses args, calls the package, prints the index path."""
    from hoop_vision.match.build import LibraryClip
    from hoop_vision.match.build import build_library as package_build_library

    library_root = tmp_path / "library"
    library_root.mkdir()
    (library_root / "alpha.mp4").write_bytes(b"clip")
    manifest = library_root / "manifest.json"
    _write_manifest(
        manifest,
        [
            {
                "player_id": "alpha",
                "player_name": "Alpha shooter",
                "clip": "alpha.mp4",
            }
        ],
    )
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"

    def build_library_with_fixture_processing(
        library_root_arg: Path,
        manifest_path: Path,
        *,
        processed_root_arg: Path | None = None,
        catalog_path_arg: Path | None = None,
    ) -> Path:
        def process_clip(clip: LibraryClip):
            return _save_analyzed_clip_at(
                processed_root_arg or processed_root,
                catalog_path_arg or catalog_path,
                clip.shot_id,
                clip.player_id,
                clip.player_name,
            )

        return package_build_library(
            library_root_arg,
            manifest_path,
            processed_root=processed_root_arg,
            catalog_path=catalog_path_arg,
            process_clip=process_clip,
        )

    cli = _load_build_library_cli()
    monkeypatch.setattr(
        cli,
        "build_library",
        lambda library_root_arg, manifest_path, *, processed_root=None, catalog_path=None: (
            build_library_with_fixture_processing(
                library_root_arg,
                manifest_path,
                processed_root_arg=processed_root,
                catalog_path_arg=catalog_path,
            )
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_library.py",
            "--library-root",
            str(library_root),
            "--manifest",
            str(manifest),
            "--processed-root",
            str(processed_root),
            "--catalog-path",
            str(catalog_path),
        ],
    )

    cli.main()

    index_path = library_root / "library.json"
    captured = capsys.readouterr()
    assert captured.out.strip() == str(index_path)
    assert index_path.is_file()
    players = load_library(library_root)
    assert len(players) == 1
    assert players[0].player_id == "alpha"


def test_build_library_missing_clip_raises(tmp_path: Path) -> None:
    """Builder raises FileNotFoundError when a manifest clip is absent."""
    from hoop_vision.match.build import build_library

    library_root = tmp_path / "library"
    library_root.mkdir()
    manifest = library_root / "manifest.json"
    _write_manifest(
        manifest,
        [
            {
                "player_id": "alpha",
                "player_name": "Alpha shooter",
                "clip": "missing.mp4",
            }
        ],
    )

    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        build_library(
            library_root,
            manifest,
            processed_root=tmp_path / "processed",
            catalog_path=tmp_path / "catalog" / "shots.sqlite",
        )


def test_build_library_missing_clip_skips_model_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Missing clips fail before default processor loads weights."""
    from hoop_vision.match.build import build_library

    def models_must_not_load(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("model load must not run for missing clip")

    monkeypatch.setattr(
        "hoop_vision.match.build.load_basketball_detector",
        models_must_not_load,
    )
    monkeypatch.setattr("hoop_vision.match.build.load_rtmw3d", models_must_not_load)

    library_root = tmp_path / "library"
    library_root.mkdir()
    manifest = library_root / "manifest.json"
    _write_manifest(
        manifest,
        [
            {
                "player_id": "alpha",
                "player_name": "Alpha shooter",
                "clip": "missing.mp4",
            }
        ],
    )

    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        build_library(
            library_root,
            manifest,
            processed_root=tmp_path / "processed",
            catalog_path=tmp_path / "catalog" / "shots.sqlite",
        )
