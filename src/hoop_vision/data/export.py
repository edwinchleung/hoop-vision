"""Query catalog shots and load pose tensors for later dataset work."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

from hoop_vision.data.records import list_shots, load_shot
from hoop_vision.data.schema import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_PROCESSED_ROOT,
    CatalogRow,
)


@dataclass(frozen=True, slots=True)
class ShotTensors:
    """One shot as NumPy arrays, preferring smoothed keypoints when present."""

    shot_id: str
    run_id: str
    keypoints_3d: np.ndarray
    keypoints_2d: np.ndarray
    scores: np.ndarray
    timestamps: np.ndarray
    keypoints_3d_raw: np.ndarray
    keypoints_2d_raw: np.ndarray
    labels: dict[str, str]


def query_records(
    *,
    shot_id: str | None = None,
    player_name: str | None = None,
    source_type: str | None = None,
    require_quality_flags: Sequence[str] | None = None,
    exclude_quality_flags: Sequence[str] | None = None,
    player_id: str | None = None,
    shot_type: str | None = None,
    make_miss: str | None = None,
    camera_view: str | None = None,
    catalog_path: Path | None = None,
    processed_root: Path | None = None,
) -> list[CatalogRow]:
    """Filter catalog rows by player, source, quality flags, and labels."""
    catalog = DEFAULT_CATALOG_PATH if catalog_path is None else Path(catalog_path)
    rows = list_shots(
        shot_id=shot_id,
        player_name=player_name,
        source_type=source_type,
        catalog_path=catalog,
    )
    required = tuple(require_quality_flags or ())
    excluded = tuple(exclude_quality_flags or ())
    label_filters = {
        "player_id": player_id,
        "shot_type": shot_type,
        "make_miss": make_miss,
        "camera_view": camera_view,
    }
    matched: list[CatalogRow] = []
    for row in rows:
        flags = set(row.quality_flags)
        if required and not set(required).issubset(flags):
            continue
        if excluded and flags.intersection(excluded):
            continue
        if any(
            value is not None and row.labels.get(key) != value
            for key, value in label_filters.items()
        ):
            continue
        if processed_root is not None and not _record_under_root(row.record_dir, processed_root):
            continue
        matched.append(row)
    return matched


def load_shot_tensors(
    shot_id: str,
    run_id: str | None = None,
    *,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
) -> ShotTensors:
    """Load one shot as float32 tensors, preferring smoothed keypoints when present."""
    record = load_shot(
        shot_id,
        run_id,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    keypoints_3d = (
        record.keypoints_3d if record.keypoints_3d_smooth is None else record.keypoints_3d_smooth
    )
    keypoints_2d = (
        record.keypoints_2d if record.keypoints_2d_smooth is None else record.keypoints_2d_smooth
    )
    return ShotTensors(
        shot_id=record.meta.shot_id,
        run_id=record.meta.run_id,
        keypoints_3d=keypoints_3d,
        keypoints_2d=keypoints_2d,
        scores=record.scores,
        timestamps=record.timestamps,
        keypoints_3d_raw=record.keypoints_3d,
        keypoints_2d_raw=record.keypoints_2d,
        labels=dict(record.meta.labels),
    )


def load_batch(
    shot_ids: Sequence[str],
    *,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
) -> list[ShotTensors]:
    """Load each shot as tensors. Variable frame counts are left unpadded."""
    return [
        load_shot_tensors(
            shot_id,
            processed_root=processed_root,
            catalog_path=catalog_path,
        )
        for shot_id in shot_ids
    ]


def as_torch(batch_item: ShotTensors) -> dict[str, torch.Tensor]:
    """Convert one shot's NumPy arrays to torch tensors."""
    import torch

    return {
        "keypoints_3d": torch.from_numpy(np.ascontiguousarray(batch_item.keypoints_3d)),
        "keypoints_2d": torch.from_numpy(np.ascontiguousarray(batch_item.keypoints_2d)),
        "scores": torch.from_numpy(np.ascontiguousarray(batch_item.scores)),
        "timestamps": torch.from_numpy(np.ascontiguousarray(batch_item.timestamps)),
        "keypoints_3d_raw": torch.from_numpy(np.ascontiguousarray(batch_item.keypoints_3d_raw)),
        "keypoints_2d_raw": torch.from_numpy(np.ascontiguousarray(batch_item.keypoints_2d_raw)),
    }


def export_split_manifest(
    path: Path,
    shot_ids: Sequence[str],
    split_name: str,
    *,
    catalog_path: Path | None = None,
    processed_root: Path | None = None,
) -> Path:
    """Write a JSON split listing shot ids, run ids, record dirs, and labels."""
    catalog = DEFAULT_CATALOG_PATH if catalog_path is None else Path(catalog_path)
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    shots: list[dict[str, object]] = []
    for shot_id in shot_ids:
        record = load_shot(shot_id, processed_root=root, catalog_path=catalog)
        shots.append(
            {
                "shot_id": record.meta.shot_id,
                "run_id": record.meta.run_id,
                "record_dir": str(record.record_dir),
                "labels": dict(record.meta.labels),
            }
        )
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"split_name": split_name, "shots": shots}
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _record_under_root(record_dir: str, processed_root: Path) -> bool:
    return Path(record_dir).resolve().is_relative_to(Path(processed_root).resolve())
