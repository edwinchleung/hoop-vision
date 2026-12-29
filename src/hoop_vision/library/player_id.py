"""Derive a library player_id from a typed player name."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

from hoop_vision.data.paths import resolve_library_root
from hoop_vision.data.schema import require_path_id
from hoop_vision.match.library import LIBRARY_INDEX_NAME, LibraryPlayer, load_library

_NON_SLUG = re.compile(r"[^a-z0-9]+")


class _NamedPlayer(Protocol):
    player_id: str
    player_name: str


def normalize_player_name(player_name: str) -> str:
    """Return a casefolded name with collapsed internal whitespace."""
    return " ".join(player_name.split()).casefold()


def resolve_player_id(player_name: str, existing_players: Sequence[object]) -> str:
    """Reuse a library name match, otherwise slug the name with a collision suffix."""
    if not player_name.strip():
        raise ValueError("player_name is required")
    name_key = normalize_player_name(player_name)
    taken_ids: set[str] = set()
    for player in existing_players:
        player_id, existing_name = _player_fields(player)
        taken_ids.add(player_id)
        if normalize_player_name(existing_name) == name_key:
            return require_path_id(player_id, "player_id")
    slug = _slug_player_name(player_name)
    if not slug:
        raise ValueError("player_id could not be derived from player_name")
    candidate = slug
    suffix = 2
    while candidate in taken_ids:
        candidate = f"{slug}-{suffix}"
        suffix += 1
    return require_path_id(candidate, "player_id")


def load_library_players(library_root: Path | None = None) -> list[LibraryPlayer]:
    """Return library players, or an empty list when library.json is missing."""
    root = Path(library_root) if library_root is not None else resolve_library_root()
    if not (root / LIBRARY_INDEX_NAME).is_file():
        return []
    return load_library(root)


def _slug_player_name(player_name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", player_name)
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    return _NON_SLUG.sub("-", without_marks.lower()).strip("-")


def _player_fields(player: object) -> tuple[str, str]:
    if isinstance(player, Mapping):
        return str(player["player_id"]), str(player["player_name"])
    named = cast(_NamedPlayer, player)
    return str(named.player_id), str(named.player_name)
