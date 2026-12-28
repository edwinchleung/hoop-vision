"""Broadcast shooter lock from fake person and ball detections."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hoop_vision.ingest.broadcast import (
    load_broadcast_track,
    lock_broadcast_shooter,
    save_broadcast_track,
    track_people,
)
from hoop_vision.ingest.detect import BallBox, load_basketball_detector
from hoop_vision.ingest.phone import PersonBox


def _box(x1: float, y1: float, x2: float, y2: float) -> PersonBox:
    """Build a person box from xyxy corners."""
    return PersonBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _ball(x1: float, y1: float, x2: float, y2: float) -> BallBox:
    """Build a ball box from xyxy corners."""
    return BallBox(x1=x1, y1=y1, x2=x2, y2=y2)


def test_two_player_broadcast_without_cue_requires_click_or_jersey() -> None:
    """Two visible players need a click or jersey even when the ball is near one of them."""
    player_a = _box(10, 10, 40, 90)
    player_b = _box(180, 10, 280, 150)
    ball = _ball(22, 70, 32, 80)

    with pytest.raises(ValueError, match="click or jersey"):
        lock_broadcast_shooter([[player_a, player_b]], [ball])


def test_single_player_broadcast_can_seed_from_nearby_ball() -> None:
    """A single visible ball handler can lock without a click or jersey."""
    player = _box(10, 10, 40, 90)
    later = _box(12, 12, 42, 92)
    ball = _ball(22, 70, 32, 80)

    track = lock_broadcast_shooter([[player], [later]], [ball, ball])

    assert track.boxes[0] == player
    assert track.boxes[1] == later
    assert track.track_ids == [1, 1]


def test_no_ball_without_click_raises() -> None:
    """Auto lock without a ball raises and asks for a click."""
    player_a = _box(10, 10, 40, 90)
    player_b = _box(180, 10, 280, 150)

    with pytest.raises(ValueError, match="click"):
        lock_broadcast_shooter([[player_a, player_b]], [None])


def test_ball_far_from_everyone_without_click_raises() -> None:
    """A ball farther than 1.25x person height from every player asks for a click."""
    player_a = _box(10, 10, 40, 90)
    player_b = _box(180, 10, 280, 150)
    far_ball = _ball(400, 400, 410, 410)

    with pytest.raises(ValueError, match="click"):
        lock_broadcast_shooter([[player_a, player_b]], [far_ball])


def test_click_on_player_b_locks_b() -> None:
    """A click on player B overrides the ball-near-hands heuristic."""
    player_a = _box(10, 10, 40, 90)
    player_b = _box(180, 10, 280, 150)
    ball_near_a = _ball(22, 70, 32, 80)

    track = lock_broadcast_shooter(
        [[player_a, player_b]],
        [ball_near_a],
        click_xy=(230.0, 80.0),
    )

    assert track.boxes[0] == player_b
    assert track.track_ids == [1]


def test_click_miss_raises() -> None:
    """A click that hits no person box raises ValueError."""
    player_a = _box(10, 10, 40, 90)
    player_b = _box(180, 10, 280, 150)
    ball = _ball(22, 70, 32, 80)

    with pytest.raises(ValueError):
        lock_broadcast_shooter(
            [[player_a, player_b]],
            [ball],
            click_xy=(500.0, 500.0),
        )


def test_tracker_keeps_ids_when_people_swap_with_iou_overlap() -> None:
    """Two people can swap sides if each box still matches the previous box by IoU."""
    a_boxes = [_box(x, 0, x + 40, 40) for x in range(0, 91, 15)]
    b_boxes = [_box(x, 50, x + 40, 90) for x in range(90, -1, -15)]
    detections: list[list[PersonBox]] = []
    for index, (box_a, box_b) in enumerate(zip(a_boxes, b_boxes, strict=True)):
        if index < 3:
            detections.append([box_a, box_b])
        else:
            detections.append([box_b, box_a])

    tracks = track_people(detections)

    id_a = tracks[0][0].track_id
    id_b = tracks[0][1].track_id
    assert id_a != id_b
    for index, frame in enumerate(tracks):
        boxes_by_id = {person.track_id: person.box for person in frame}
        assert boxes_by_id[id_a] == a_boxes[index]
        assert boxes_by_id[id_b] == b_boxes[index]


def test_missing_weights_raise_file_not_found(tmp_path: Path) -> None:
    """Loading the basketball detector without local weights raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="basketball-players.pt"):
        load_basketball_detector(tmp_path)


def test_missing_track_id_carries_previous_box() -> None:
    """If the locked person is missing on a later frame, keep the previous box."""
    player_a = _box(10, 10, 40, 90)
    player_b = _box(180, 10, 280, 150)
    ball = _ball(22, 70, 32, 80)
    later_b = _box(182, 12, 282, 152)

    track = lock_broadcast_shooter(
        [[player_a, player_b], [later_b]],
        [ball, ball],
        click_xy=(20.0, 40.0),
    )

    assert track.boxes[0] == player_a
    assert track.boxes[1] == player_a
    assert track.track_ids == [1, 1]


def test_broadcast_track_json_round_trip(tmp_path: Path) -> None:
    """Writer and reader round-trip broadcast track.json under an injectable root."""
    player_a = _box(10, 10, 40, 90)
    later = _box(12, 12, 42, 92)
    ball = _ball(22, 70, 32, 80)
    track = lock_broadcast_shooter([[player_a], [later]], [ball, ball])
    processed_root = tmp_path / "processed"

    path = save_broadcast_track(
        "shot-broadcast-001",
        "run-001",
        track,
        processed_root=processed_root,
    )
    loaded = load_broadcast_track(
        "shot-broadcast-001",
        "run-001",
        processed_root=processed_root,
    )

    assert path == processed_root / "shot-broadcast-001" / "run-001" / "track.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["source_type"] == "broadcast"
    assert payload["boxes"] == [[10, 10, 40, 90], [12, 12, 42, 92]]
    assert payload["track_ids"] == [1, 1]
    assert loaded.boxes == track.boxes
    assert loaded.track_ids == track.track_ids
    assert not (path.parent / "meta.json").exists()
    assert not (path.parent / "pose.npz").exists()
