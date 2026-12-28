"""Catalog lookup for library-labeled shots used in match pose playback."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from hoop_vision.data.playback import pose_playback_arrays
from hoop_vision.data.records import list_shots, load_shot
from hoop_vision.data.schema import DEFAULT_CATALOG_PATH, DEFAULT_PROCESSED_ROOT

_CATALOG_LOAD_ERRORS = (
    FileNotFoundError,
    OSError,
    ValueError,
    KeyError,
    json.JSONDecodeError,
    zipfile.BadZipFile,
)


def latest_catalog_for_player(
    player_id: str,
    *,
    catalog_path: Path | None = None,
) -> tuple[str | None, str | None]:
    """Return the newest catalog row whose labels.player_id matches."""
    catalog = DEFAULT_CATALOG_PATH if catalog_path is None else Path(catalog_path)
    matches = [
        row for row in list_shots(catalog_path=catalog) if row.labels.get("player_id") == player_id
    ]
    if not matches:
        return None, None
    matches.sort(key=lambda row: row.created_at, reverse=True)
    newest = matches[0]
    return newest.shot_id, newest.run_id


def load_catalog_match_pose(
    upper_player_id: str,
    base_player_id: str,
    *,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
) -> tuple[str, np.ndarray, np.ndarray] | None:
    """Load 2d joints and scores for upper then base player catalog runs when present."""
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    for player_id in (upper_player_id, base_player_id):
        shot_id, run_id = latest_catalog_for_player(player_id, catalog_path=catalog_path)
        if shot_id is None or run_id is None:
            continue
        try:
            record = load_shot(
                shot_id,
                run_id,
                processed_root=root,
                catalog_path=catalog_path,
            )
        except _CATALOG_LOAD_ERRORS:
            continue
        joints, scores, _ = pose_playback_arrays(record)
        return player_id, joints, scores
    return None
