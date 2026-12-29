"""Derive library player_id from a typed player name."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hoop_vision.library.player_id import (
    load_library_players,
    normalize_player_name,
    resolve_player_id,
)


def test_normalize_player_name_strips_and_collapses_whitespace() -> None:
    """Compare names after strip and internal whitespace collapse."""
    assert normalize_player_name("  Stephen   Curry  ") == "stephen curry"


def test_resolve_reuses_case_insensitive_name_match() -> None:
    """A library name match reuses that player's id."""
    existing = [{"player_id": "curry", "player_name": "Stephen Curry"}]
    assert resolve_player_id("  stephen   curry ", existing) == "curry"


def test_resolve_reuses_first_duplicate_normalized_name() -> None:
    """When two library names normalize the same, reuse the first match."""
    existing = [
        {"player_id": "first", "player_name": "Stephen Curry"},
        {"player_id": "second", "player_name": "stephen  curry"},
    ]
    assert resolve_player_id("STEPHEN CURRY", existing) == "first"


def test_resolve_slugs_unmatched_name() -> None:
    """An unmatched name becomes a lowercase hyphen slug."""
    assert resolve_player_id("Stephen Curry", []) == "stephen-curry"


def test_resolve_slug_strips_accents_and_punctuation() -> None:
    """Slug drops combining marks and collapses non-alphanumerics."""
    assert resolve_player_id("José  Calderón!", []) == "jose-calderon"


def test_resolve_appends_suffix_when_slug_taken_by_other_name() -> None:
    """A slug owned by a different name gets -2, then -3."""
    existing = [
        {"player_id": "stephen-curry", "player_name": "Wardell Curry"},
        {"player_id": "stephen-curry-2", "player_name": "Another Curry"},
    ]
    assert resolve_player_id("Stephen Curry", existing) == "stephen-curry-3"


def test_resolve_rejects_empty_name() -> None:
    """Whitespace-only names cannot produce a player id."""
    with pytest.raises(ValueError, match="player_name"):
        resolve_player_id("   ", [])


def test_resolve_rejects_punctuation_only_name() -> None:
    """A name that slugs to empty is invalid."""
    with pytest.raises(ValueError, match="player_id"):
        resolve_player_id("!!!", [])


def test_load_library_players_missing_index_is_empty(tmp_path: Path) -> None:
    """A missing library.json means there are no existing players."""
    assert load_library_players(tmp_path) == []


def test_load_library_players_reads_index(tmp_path: Path) -> None:
    """Existing library players are loaded from library.json."""
    payload = {
        "players": [
            {
                "player_id": "curry",
                "player_name": "Stephen Curry",
                "base_features": {"hip_drop": 0.1},
                "upper_features": {"release_angle": 45.0},
            }
        ]
    }
    (tmp_path / "library.json").write_text(json.dumps(payload), encoding="utf-8")

    players = load_library_players(tmp_path)

    assert len(players) == 1
    assert players[0].player_id == "curry"
    assert players[0].player_name == "Stephen Curry"


def test_load_library_players_invalid_index_raises(tmp_path: Path) -> None:
    """A corrupt library index is an error, not an empty player list."""
    (tmp_path / "library.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError):
        load_library_players(tmp_path)
