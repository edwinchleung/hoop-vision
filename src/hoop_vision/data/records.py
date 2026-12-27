"""Write, load, and list versioned shot records."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from hoop_vision.data.catalog import insert_run, latest_run_id, query_shots
from hoop_vision.data.schema import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_PROCESSED_ROOT,
    POSE_KEYS,
    CatalogRow,
    ShotMeta,
    ShotRecord,
    empty_shot_features,
    meta_from_mapping,
    parse_labels,
    parse_model_pair,
    parse_quality_flags,
    parse_source_type,
    require_path_id,
    shot_features_from_mapping,
    validate_pose_arrays,
)
from hoop_vision.versioning import collect_stamp


def save_shot(
    shot_id: str,
    keypoints_3d: np.ndarray,
    keypoints_2d: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    *,
    source_type: str,
    fps: float,
    player_name: str | None = None,
    camera_notes: str = "",
    model_ids: Mapping[str, str] | None = None,
    model_hashes: Mapping[str, str] | None = None,
    quality_flags: Sequence[str] | None = None,
    labels: Mapping[str, str] | None = None,
    shot: Mapping[str, object] | None = None,
    keypoints_3d_smooth: np.ndarray | None = None,
    keypoints_2d_smooth: np.ndarray | None = None,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
) -> ShotRecord:
    """Write a new versioned shot run and insert a catalog row."""
    shot_id = require_path_id(shot_id, "shot_id")
    pose = validate_pose_arrays(
        keypoints_3d,
        keypoints_2d,
        scores,
        timestamps,
        keypoints_3d_smooth,
        keypoints_2d_smooth,
    )
    kp3, kp2, score_arr, times, smooth_3d, smooth_2d = pose
    stamp = collect_stamp()
    meta = ShotMeta(
        schema_version=stamp.schema_version,
        pipeline_version=stamp.pipeline_version,
        git_sha=stamp.git_sha,
        git_dirty=stamp.git_dirty,
        run_id=stamp.run_id,
        shot_id=shot_id,
        source_type=parse_source_type(source_type),
        player_name=player_name,
        fps=float(fps),
        frame_count=int(times.shape[0]),
        camera_notes=camera_notes,
        model_ids=parse_model_pair(model_ids),
        model_hashes=parse_model_pair(model_hashes),
        quality_flags=parse_quality_flags(quality_flags),
        labels=parse_labels(labels),
        created_at=stamp.created_at,
    )
    features = empty_shot_features() if shot is None else shot_features_from_mapping(shot)
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    catalog = DEFAULT_CATALOG_PATH if catalog_path is None else Path(catalog_path)
    record_dir = root / shot_id / meta.run_id
    if record_dir.exists():
        raise FileExistsError(f"run directory already exists: {record_dir}")
    record_dir.mkdir(parents=True, exist_ok=False)
    _write_json(record_dir / "meta.json", meta.as_dict())
    _write_pose(record_dir / "pose.npz", kp3, kp2, score_arr, times, smooth_3d, smooth_2d)
    _write_json(record_dir / "shot.json", features.as_dict())
    insert_run(catalog, meta, record_dir)
    return ShotRecord(
        meta=meta,
        keypoints_3d=kp3,
        keypoints_2d=kp2,
        scores=score_arr,
        timestamps=times,
        shot=features,
        record_dir=record_dir,
        keypoints_3d_smooth=smooth_3d,
        keypoints_2d_smooth=smooth_2d,
    )


def load_shot(
    shot_id: str,
    run_id: str | None = None,
    *,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
) -> ShotRecord:
    """Load a shot record. Uses the latest catalog run when run_id is omitted."""
    shot_id = require_path_id(shot_id, "shot_id")
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    catalog = DEFAULT_CATALOG_PATH if catalog_path is None else Path(catalog_path)
    resolved_run = run_id if run_id is not None else latest_run_id(catalog, shot_id)
    resolved_run = require_path_id(resolved_run, "run_id")
    record_dir = root / shot_id / resolved_run
    meta_path = record_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(record_dir)
    meta = meta_from_mapping(json.loads(meta_path.read_text(encoding="utf-8")))
    pose = _read_pose(record_dir / "pose.npz")
    kp3, kp2, score_arr, times, smooth_3d, smooth_2d = validate_pose_arrays(
        pose["keypoints_3d"],
        pose["keypoints_2d"],
        pose["scores"],
        pose["timestamps"],
        pose.get("keypoints_3d_smooth"),
        pose.get("keypoints_2d_smooth"),
    )
    shot_payload = json.loads((record_dir / "shot.json").read_text(encoding="utf-8"))
    return ShotRecord(
        meta=meta,
        keypoints_3d=kp3,
        keypoints_2d=kp2,
        scores=score_arr,
        timestamps=times,
        shot=shot_features_from_mapping(shot_payload),
        record_dir=record_dir,
        keypoints_3d_smooth=smooth_3d,
        keypoints_2d_smooth=smooth_2d,
    )


def list_shots(
    *,
    shot_id: str | None = None,
    player_name: str | None = None,
    source_type: str | None = None,
    catalog_path: Path | None = None,
) -> list[CatalogRow]:
    """Query catalog rows by shot_id, player, or source type."""
    catalog = DEFAULT_CATALOG_PATH if catalog_path is None else Path(catalog_path)
    return query_shots(
        catalog,
        shot_id=shot_id,
        player_name=player_name,
        source_type=source_type,
    )


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_pose(
    path: Path,
    keypoints_3d: np.ndarray,
    keypoints_2d: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    keypoints_3d_smooth: np.ndarray | None,
    keypoints_2d_smooth: np.ndarray | None,
) -> None:
    arrays: dict[str, np.ndarray] = {
        "keypoints_3d": keypoints_3d,
        "keypoints_2d": keypoints_2d,
        "scores": scores,
        "timestamps": timestamps,
    }
    if keypoints_3d_smooth is not None:
        arrays["keypoints_3d_smooth"] = keypoints_3d_smooth
    if keypoints_2d_smooth is not None:
        arrays["keypoints_2d_smooth"] = keypoints_2d_smooth
    np.savez(path, **arrays)


def _read_pose(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        loaded = {key: np.array(archive[key], dtype=np.float32) for key in archive.files}
    missing = [key for key in POSE_KEYS if key not in loaded]
    if missing:
        raise ValueError(f"pose.npz missing arrays: {missing}")
    return loaded
