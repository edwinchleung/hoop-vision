"""NBA motion library: one canonical Base and Upper signature per player."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.data.schema import ShotRecord

LIBRARY_INDEX_NAME = "library.json"


@dataclass(frozen=True, slots=True)
class LibraryPlayer:
    """One NBA player's canonical Base and Upper signatures."""

    player_id: str
    player_name: str
    base_features: dict[str, object]
    upper_features: dict[str, object]


def load_library(library_root: Path) -> list[LibraryPlayer]:
    """Return stored library players. Missing library.json raises FileNotFoundError."""
    index_path = Path(library_root) / LIBRARY_INDEX_NAME
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or "players" not in payload:
        raise ValueError("library.json must contain a players list")
    players_raw = payload["players"]
    if not isinstance(players_raw, list):
        raise ValueError("library.json players must be a list")
    return [_player_from_mapping(item) for item in players_raw]


def build_library_from_records(
    library_root: Path,
    records: Sequence[ShotRecord],
) -> Path:
    """Write one median Base and Upper signature per player from analyzed shots."""
    root = Path(library_root)
    root.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[ShotRecord]] = {}
    for record in records:
        player_id = _require_player_id(record)
        grouped.setdefault(player_id, []).append(record)
    players = [
        _player_from_grouped_records(player_id, player_records)
        for player_id, player_records in grouped.items()
    ]
    return write_library_players(root, players)


def write_library_players(library_root: Path, players: Sequence[LibraryPlayer]) -> Path:
    """Atomically write library.json from canonical player signatures."""
    root = Path(library_root)
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / LIBRARY_INDEX_NAME
    payload = {
        "players": [
            {
                "player_id": player.player_id,
                "player_name": player.player_name,
                "base_features": player.base_features,
                "upper_features": player.upper_features,
            }
            for player in players
        ]
    }
    _write_library_index(index_path, payload)
    return index_path


def _require_player_id(record: ShotRecord) -> str:
    player_id = record.meta.labels.get("player_id")
    if not player_id:
        raise ValueError(f"shot {record.meta.shot_id} is missing labels.player_id")
    if not record.shot.base_features or not record.shot.upper_features:
        raise ValueError(f"shot {record.meta.shot_id} is missing Base or Upper features")
    return player_id


def _player_from_grouped_records(
    player_id: str,
    records: Sequence[ShotRecord],
) -> LibraryPlayer:
    return LibraryPlayer(
        player_id=player_id,
        player_name=_first_player_name(records, player_id),
        base_features=_median_features([dict(record.shot.base_features) for record in records]),
        upper_features=_median_features([dict(record.shot.upper_features) for record in records]),
    )


def _first_player_name(records: Sequence[ShotRecord], player_id: str) -> str:
    for record in records:
        name = record.meta.player_name
        if name:
            return name
    return player_id


def _median_features(feature_maps: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Median scalars and element-wise median curves, keeping first-map key order."""
    keys = list(feature_maps[0].keys())
    return {key: _median_feature([features[key] for features in feature_maps]) for key in keys}


def _median_feature(values: Sequence[object]) -> object:
    first = values[0]
    if _is_numeric_curve(first):
        stacked = np.stack([np.asarray(value, dtype=np.float64) for value in values], axis=0)
        return [float(sample) for sample in np.median(stacked, axis=0)]
    if isinstance(first, (int, float, np.integer, np.floating)):
        return float(np.median(np.asarray(values, dtype=np.float64)))
    return first


def _is_numeric_curve(value: object) -> bool:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return False
    return bool(value) and all(
        isinstance(item, (int, float, np.integer, np.floating)) for item in value
    )


def _write_library_index(index_path: Path, payload: Mapping[str, object]) -> None:
    """Write library.json via a same-directory temp file, then replace."""
    tmp_path = index_path.with_name(f".{index_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, index_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _player_from_mapping(payload: object) -> LibraryPlayer:
    if not isinstance(payload, Mapping):
        raise ValueError("library player must be an object")
    missing = [
        key
        for key in ("player_id", "player_name", "base_features", "upper_features")
        if key not in payload
    ]
    if missing:
        raise ValueError(f"library player missing fields: {missing}")
    base_features = payload["base_features"]
    upper_features = payload["upper_features"]
    if not isinstance(base_features, Mapping) or not isinstance(upper_features, Mapping):
        raise ValueError("library player features must be objects")
    return LibraryPlayer(
        player_id=str(payload["player_id"]),
        player_name=str(payload["player_name"]),
        base_features={str(key): value for key, value in base_features.items()},
        upper_features={str(key): value for key, value in upper_features.items()},
    )
