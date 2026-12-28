"""Phone shooter lock from fake person boxes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hoop_vision.ingest.phone import (
    PersonBox,
    load_phone_track,
    lock_phone_shooter,
    save_phone_track,
    save_track_sidecar,
)


def _box(x1: float, y1: float, x2: float, y2: float) -> PersonBox:
    """Build a person box from xyxy corners."""
    return PersonBox(x1=x1, y1=y1, x2=x2, y2=y2)


def test_heuristic_picks_larger_person() -> None:
    """Single-player clips without cues lock the only visible person."""
    shooter = _box(10, 10, 40, 80)
    later = _box(12, 12, 42, 82)
    track = lock_phone_shooter([[shooter], [later]])

    assert track.boxes[0] == shooter
    assert track.boxes[1] == later
    assert track.track_ids == [1, 1]


def test_two_player_phone_clip_requires_cue() -> None:
    """Two visible players on one frame require a click or jersey number."""
    smaller = _box(10, 10, 30, 50)
    larger = _box(80, 10, 140, 90)

    with pytest.raises(ValueError, match="click or jersey"):
        lock_phone_shooter([[smaller, larger]])


def test_click_locks_smaller_person() -> None:
    """A click on the smaller person overrides the largest-person heuristic."""
    smaller = _box(10, 10, 30, 50)
    larger = _box(80, 10, 140, 90)
    track = lock_phone_shooter([[smaller, larger]], click_xy=(20.0, 30.0))

    assert track.boxes[0] == smaller
    assert track.track_ids == [1]


def test_click_miss_raises() -> None:
    """A click that hits no person box raises ValueError."""
    smaller = _box(10, 10, 30, 50)
    larger = _box(80, 10, 140, 90)

    with pytest.raises(ValueError):
        lock_phone_shooter([[smaller, larger]], click_xy=(200.0, 200.0))


def test_overlapping_click_picks_smallest_box() -> None:
    """When several boxes contain the click, lock the smallest person."""
    inner = _box(20, 20, 40, 50)
    outer = _box(10, 10, 80, 90)
    track = lock_phone_shooter([[inner, outer]], click_xy=(30.0, 35.0))

    assert track.boxes[0] == inner
    assert track.track_ids == [1]


def test_low_iou_carries_previous_box() -> None:
    """If the best later IoU is below 0.1, keep the previous box and track_id."""
    shooter = _box(10, 10, 40, 80)
    far_away = _box(200, 200, 230, 270)
    track = lock_phone_shooter([[shooter], [far_away]])

    assert track.boxes[0] == shooter
    assert track.boxes[1] == shooter
    assert track.track_ids == [1, 1]


def test_later_frames_follow_by_iou_not_largest_area() -> None:
    """After the first lock, follow the same person by IoU, not a newly larger box."""
    shooter_f0 = _box(10, 10, 40, 80)
    other_f0 = _box(100, 10, 120, 40)
    shooter_f1 = _box(12, 12, 42, 82)
    larger_newcomer = _box(90, 5, 160, 95)
    track = lock_phone_shooter(
        [[shooter_f0, other_f0], [shooter_f1, larger_newcomer]],
        click_xy=(20.0, 40.0),
    )

    assert track.boxes[0] == shooter_f0
    assert track.boxes[1] == shooter_f1
    assert track.track_ids == [1, 1]


def test_gap_frame_carries_previous_box() -> None:
    """A frame with no detections keeps the previous box and track_id 1."""
    shooter = _box(10, 10, 40, 80)
    later = _box(11, 11, 41, 81)
    track = lock_phone_shooter([[shooter], [], [later]])

    assert track.boxes[0] == shooter
    assert track.boxes[1] == shooter
    assert track.boxes[2] == later
    assert track.track_ids == [1, 1, 1]


def test_track_json_round_trip(tmp_path: Path) -> None:
    """Writer and reader round-trip track.json under an injectable processed root."""
    shooter = _box(10, 10, 40, 80)
    later = _box(12, 12, 42, 82)
    track = lock_phone_shooter([[shooter], [later]])
    processed_root = tmp_path / "processed"

    path = save_phone_track(
        "shot-phone-001",
        "run-001",
        track,
        processed_root=processed_root,
    )
    loaded = load_phone_track(
        "shot-phone-001",
        "run-001",
        processed_root=processed_root,
    )

    assert path == processed_root / "shot-phone-001" / "run-001" / "track.json"
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["shot_id"] == "shot-phone-001"
    assert payload["run_id"] == "run-001"
    assert payload["source_type"] == "phone"
    assert payload["boxes"] == [[10, 10, 40, 80], [12, 12, 42, 82]]
    assert payload["track_ids"] == [1, 1]
    assert loaded.boxes == track.boxes
    assert loaded.track_ids == track.track_ids
    assert not (path.parent / "meta.json").exists()
    assert not (path.parent / "pose.npz").exists()


def test_track_json_round_trips_identity_model_hashes(tmp_path: Path) -> None:
    """Optional identity weight hashes round-trip on track.json."""
    shooter = _box(10, 10, 40, 80)
    processed_root = tmp_path / "processed"
    path = save_track_sidecar(
        "shot-phone-002",
        "run-001",
        [shooter],
        [1],
        source_type="phone",
        processed_root=processed_root,
        model_hashes={"reid": "abc", "jersey": "def"},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["model_hashes"] == {"reid": "abc", "jersey": "def"}
