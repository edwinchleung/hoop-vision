"""CPU tests for shooter identity fusion with mocked cues."""

from __future__ import annotations

from pathlib import Path

import pytest

from hoop_vision.ingest.broadcast import TrackedPerson, lock_broadcast_shooter
from hoop_vision.ingest.identity import IdentityConflictError, JerseyVote, lock_shooter_identity
from hoop_vision.ingest.phone import PersonBox, lock_phone_shooter
from hoop_vision.ingest.team_color import TeamColorLabel


def _box(x1: float, y1: float, x2: float, y2: float) -> PersonBox:
    return PersonBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _tracked(track_id: int, box: PersonBox) -> TrackedPerson:
    return TrackedPerson(track_id=track_id, box=box)


def _jersey(number: int | None, confidence: float) -> JerseyVote:
    return JerseyVote(number=number, confidence=confidence)


def test_crossover_keeps_clicked_player_via_team_color() -> None:
    """When track ids drift onto the wrong body, team color keeps the click."""
    player_a = _box(10, 10, 40, 80)
    player_b = _box(100, 10, 130, 80)
    player_a_later = _box(12, 12, 42, 82)
    player_b_later = _box(102, 12, 132, 82)
    tracked = [
        [_tracked(1, player_a), _tracked(2, player_b)],
        [_tracked(1, player_b_later), _tracked(2, player_a_later)],
    ]
    teams = [
        [TeamColorLabel(team_id=0), TeamColorLabel(team_id=1)],
        [TeamColorLabel(team_id=1), TeamColorLabel(team_id=0)],
    ]

    result = lock_shooter_identity(
        tracked,
        click_xy=(20.0, 30.0),
        click_frame=0,
        per_frame_team_labels=teams,
    )

    assert result.boxes[0] == player_a
    assert result.boxes[1] == player_a_later
    assert result.metadata.identity_uncertain[1] is True


def test_jersey_only_seed_selects_matching_number() -> None:
    """Jersey number alone picks the player with that read."""
    shooter = _box(10, 10, 40, 80)
    other = _box(100, 10, 130, 80)
    tracked = [[_tracked(1, other), _tracked(2, shooter)]]
    reads = [[_jersey(7, 0.2), _jersey(30, 0.9)]]

    result = lock_shooter_identity(
        tracked,
        jersey_number=30,
        per_frame_jersey_reads=reads,
    )

    assert result.boxes[0] == shooter


def test_jersey_only_without_weights_raises(tmp_path: Path) -> None:
    """Jersey-only lock fails fast when jersey weights are missing."""
    player = _box(10, 10, 40, 80)
    tracked = [[_tracked(1, player)]]

    with pytest.raises(FileNotFoundError, match="jersey"):
        lock_phone_shooter(
            [[player]],
            jersey_number=11,
            tracked_frames=tracked,
            model_root=tmp_path,
        )


def test_click_and_matching_jersey_stays_on_player() -> None:
    """Matching click and jersey stay on the same track."""
    shooter = _box(10, 10, 40, 80)
    other = _box(100, 10, 130, 80)
    shooter_later = _box(11, 11, 41, 81)
    tracked = [
        [_tracked(1, shooter), _tracked(2, other)],
        [_tracked(1, shooter_later), _tracked(2, other)],
    ]
    reads = [
        [_jersey(23, 0.9), _jersey(5, 0.9)],
        [_jersey(23, 0.9), _jersey(5, 0.2)],
    ]

    result = lock_shooter_identity(
        tracked,
        click_xy=(20.0, 30.0),
        jersey_number=23,
        per_frame_jersey_reads=reads,
    )

    assert result.boxes[0] == shooter
    assert result.boxes[1] == shooter_later


def test_click_and_later_jersey_on_reided_track_does_not_raise() -> None:
    """A later jersey read confirms the clicked shooter even if the tracker id changed."""
    shooter = _box(10, 10, 40, 80)
    other = _box(100, 10, 130, 80)
    shooter_later = _box(12, 12, 42, 82)
    tracked = [
        [_tracked(1, shooter), _tracked(2, other)],
        [_tracked(9, shooter_later), _tracked(2, other)],
    ]
    reads = [
        [_jersey(None, 0.0), _jersey(5, 0.9)],
        [_jersey(23, 0.9), _jersey(5, 0.2)],
    ]

    result = lock_shooter_identity(
        tracked,
        click_xy=(20.0, 30.0),
        jersey_number=23,
        per_frame_jersey_reads=reads,
    )

    assert result.boxes[0] == shooter
    assert result.boxes[1] == shooter_later


def test_conflicting_click_and_jersey_raises() -> None:
    """Conflicting click and jersey raise instead of silently swapping."""
    shooter = _box(10, 10, 40, 80)
    other = _box(100, 10, 130, 80)
    tracked = [[_tracked(1, shooter), _tracked(2, other)]]
    reads = [[_jersey(23, 0.9), _jersey(5, 0.9)]]

    with pytest.raises(IdentityConflictError):
        lock_shooter_identity(
            tracked,
            click_xy=(120.0, 40.0),
            jersey_number=23,
            per_frame_jersey_reads=reads,
        )


def test_opposite_team_cannot_steal_lock() -> None:
    """Opposite-team cluster labels cannot take the locked track id."""
    shooter = _box(10, 10, 40, 80)
    opponent = _box(12, 12, 42, 82)
    tracked = [
        [_tracked(1, shooter)],
        [_tracked(1, opponent)],
    ]
    teams = [
        [TeamColorLabel(team_id=0)],
        [TeamColorLabel(team_id=1)],
    ]

    result = lock_shooter_identity(
        tracked,
        click_xy=(20.0, 30.0),
        per_frame_team_labels=teams,
    )

    assert result.boxes[1] == shooter
    assert result.metadata.identity_uncertain[1] is True


def test_two_player_clip_requires_click_or_jersey() -> None:
    """Two visible players without cues fail with a clear requirement."""
    a = _box(10, 10, 40, 80)
    b = _box(100, 10, 130, 80)
    tracked = [[_tracked(1, a), _tracked(2, b)]]

    with pytest.raises(ValueError, match="click or jersey"):
        lock_shooter_identity(tracked)

    with pytest.raises(ValueError, match="click"):
        lock_broadcast_shooter([[a, b]], [None])


def test_single_player_without_cue() -> None:
    """Single-player clips still lock without click or jersey."""
    shooter = _box(10, 10, 40, 80)
    later = _box(12, 12, 42, 82)
    tracked = [[_tracked(1, shooter)], [_tracked(1, later)]]

    result = lock_shooter_identity(tracked)

    assert result.boxes[0] == shooter
    assert result.boxes[1] == later


def test_follow_jersey_conflict_reacquires_matching_player() -> None:
    """A conflicting jersey on the old track id reacquires the matching number."""
    shooter = _box(10, 10, 40, 80)
    other = _box(100, 10, 130, 80)
    shooter_later = _box(12, 12, 42, 82)
    other_later = _box(102, 12, 132, 82)
    tracked = [
        [_tracked(1, shooter), _tracked(2, other)],
        [_tracked(1, other_later), _tracked(2, shooter_later)],
    ]
    reads = [
        [_jersey(23, 0.9), _jersey(5, 0.9)],
        [_jersey(5, 0.9), _jersey(23, 0.9)],
    ]

    result = lock_shooter_identity(
        tracked,
        click_xy=(20.0, 30.0),
        jersey_number=23,
        per_frame_jersey_reads=reads,
    )

    assert result.boxes[1] == shooter_later
    assert result.locked_tracker_ids[1] == 2


def test_same_team_reacquire_skips_conflicting_jersey() -> None:
    """Same-team IoU cannot take a teammate with a high-confidence different number."""
    shooter = _box(10, 10, 40, 80)
    teammate = _box(12, 12, 42, 82)
    tracked = [
        [_tracked(1, shooter)],
        [_tracked(2, teammate)],
    ]
    reads = [
        [_jersey(23, 0.9)],
        [_jersey(11, 0.9)],
    ]

    result = lock_shooter_identity(
        tracked,
        jersey_number=23,
        per_frame_jersey_reads=reads,
    )

    assert result.boxes[1] == shooter
    assert result.metadata.identity_uncertain[1] is True


def test_jersey_only_seed_can_match_a_later_frame() -> None:
    """Jersey-only lock can seed on the first frame where the number is read."""
    other = _box(100, 10, 130, 80)
    shooter_later = _box(10, 10, 40, 80)
    tracked = [
        [_tracked(1, other)],
        [_tracked(2, shooter_later)],
    ]
    reads = [
        [_jersey(None, 0.0)],
        [_jersey(30, 0.9)],
    ]

    result = lock_shooter_identity(
        tracked,
        jersey_number=30,
        per_frame_jersey_reads=reads,
    )

    assert result.boxes[1] == shooter_later


def test_empty_first_frame_still_locks_single_player() -> None:
    """A single-player clip can start with an empty detection frame."""
    shooter = _box(10, 10, 40, 80)
    later = _box(12, 12, 42, 82)
    track = lock_phone_shooter([[], [shooter], [later]])

    assert track.boxes[1] == shooter
    assert track.boxes[2] == later


def test_click_frame_follows_track_backward() -> None:
    """Frames before the click frame follow the same tracker id backward."""
    early = _box(0, 10, 30, 80)
    click_frame_box = _box(50, 10, 80, 80)
    later = _box(52, 12, 82, 82)
    tracked = [
        [_tracked(1, early)],
        [_tracked(1, click_frame_box)],
        [_tracked(1, later)],
    ]

    result = lock_shooter_identity(
        tracked,
        click_xy=(60.0, 40.0),
        click_frame=1,
    )

    assert result.boxes[0] == early
    assert result.boxes[1] == click_frame_box
    assert result.boxes[2] == later
