"""NBA motion library: one canonical Base and Upper signature per player."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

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
    """Write one Base and Upper signature per player from analyzed shot records."""
    root = Path(library_root)
    root.mkdir(parents=True, exist_ok=True)
    players: list[LibraryPlayer] = []
    seen: set[str] = set()
    for record in records:
        player = _player_from_record(record)
        if player.player_id in seen:
            continue
        seen.add(player.player_id)
        players.append(player)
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
    index_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return index_path


def _player_from_record(record: ShotRecord) -> LibraryPlayer:
    player_id = record.meta.labels.get("player_id")
    if not player_id:
        raise ValueError(f"shot {record.meta.shot_id} is missing labels.player_id")
    if not record.shot.base_features or not record.shot.upper_features:
        raise ValueError(f"shot {record.meta.shot_id} is missing Base or Upper features")
    return LibraryPlayer(
        player_id=player_id,
        player_name=record.meta.player_name or player_id,
        base_features=dict(record.shot.base_features),
        upper_features=dict(record.shot.upper_features),
    )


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
