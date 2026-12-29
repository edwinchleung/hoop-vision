"""Team torso color clustering tests (synthetic frames only)."""

from __future__ import annotations

import numpy as np

from hoop_vision.ingest.phone import PersonBox
from hoop_vision.ingest.team_color import (
    extract_torso_lab_mean,
    label_team_colors_clip,
    label_team_colors_frame,
)
from hoop_vision.ingest.tracked import TrackedPerson


def _box(x1: float, y1: float, x2: float, y2: float) -> PersonBox:
    return PersonBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _frame_with_torso_colors(
    width: int,
    height: int,
    entries: list[tuple[PersonBox, tuple[int, int, int]]],
) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for box, bgr in entries:
        x1 = int(max(0.0, box.x1))
        y1 = int(max(0.0, box.y1))
        x2 = int(min(float(width), box.x2))
        y2 = int(min(float(height), box.y2))
        top = y1 + int(0.2 * (y2 - y1))
        bottom = y1 + int(0.5 * (y2 - y1))
        left = x1 + int(0.1 * (x2 - x1))
        right = x2 - int(0.1 * (x2 - x1))
        frame[top:bottom, left:right] = bgr
    return frame


def test_two_teams_get_different_labels() -> None:
    red = (0, 0, 220)
    blue = (220, 80, 0)
    boxes = [
        _box(10.0, 10.0, 60.0, 120.0),
        _box(80.0, 10.0, 130.0, 120.0),
        _box(150.0, 10.0, 200.0, 120.0),
        _box(220.0, 10.0, 270.0, 120.0),
    ]
    frame = _frame_with_torso_colors(
        300,
        150,
        [
            (boxes[0], red),
            (boxes[1], red),
            (boxes[2], blue),
            (boxes[3], blue),
        ],
    )
    labels = label_team_colors_frame(frame, boxes)
    team_ids = [label.team_id for label in labels]
    assert team_ids[0] == team_ids[1]
    assert team_ids[2] == team_ids[3]
    assert team_ids[0] != team_ids[2]


def test_same_team_colors_share_label() -> None:
    green = (0, 180, 0)
    boxes = [_box(20.0, 15.0, 70.0, 130.0), _box(90.0, 15.0, 140.0, 130.0)]
    frame = _frame_with_torso_colors(200, 160, [(boxes[0], green), (boxes[1], green)])
    labels = label_team_colors_frame(frame, boxes)
    assert labels[0].team_id == labels[1].team_id


def test_same_team_colors_with_small_jitter_share_label() -> None:
    """Ordinary same-team torso variation stays one cluster instead of splitting."""
    boxes = [
        _box(10.0, 10.0, 60.0, 120.0),
        _box(80.0, 10.0, 130.0, 120.0),
        _box(150.0, 10.0, 200.0, 120.0),
        _box(220.0, 10.0, 270.0, 120.0),
    ]
    greens = [(0, 180, 0), (0, 183, 3), (3, 186, 6), (6, 189, 9)]
    frame = _frame_with_torso_colors(
        300,
        150,
        list(zip(boxes, greens, strict=True)),
    )
    labels = label_team_colors_frame(frame, boxes)
    team_ids = {label.team_id for label in labels}
    assert None not in team_ids
    assert len(team_ids) == 1


def test_single_player_returns_one_cluster_without_crash() -> None:
    frame = _frame_with_torso_colors(
        120,
        100,
        [(_box(30.0, 10.0, 90.0, 90.0), (0, 0, 200))],
    )
    labels = label_team_colors_frame(frame, [_box(30.0, 10.0, 90.0, 90.0)])
    assert len(labels) == 1
    assert labels[0].team_id == 0


def test_clip_labels_stay_with_color_when_detection_order_swaps() -> None:
    """Aligned clip labels follow torso color even if box order changes."""
    red = (0, 0, 220)
    blue = (220, 80, 0)
    left = _box(10.0, 10.0, 60.0, 120.0)
    right = _box(80.0, 10.0, 130.0, 120.0)
    frame0 = _frame_with_torso_colors(160, 150, [(left, red), (right, blue)])
    frame1 = _frame_with_torso_colors(160, 150, [(left, blue), (right, red)])
    tracked = [
        [TrackedPerson(1, left), TrackedPerson(2, right)],
        [TrackedPerson(2, left), TrackedPerson(1, right)],
    ]

    labels = label_team_colors_clip([frame0, frame1], tracked)

    assert labels[0][0].team_id == labels[1][1].team_id
    assert labels[0][1].team_id == labels[1][0].team_id
    assert labels[0][0].team_id != labels[0][1].team_id


def test_clip_labels_accept_a_frame_iterator() -> None:
    """Clip team labels can be computed from a frame iterator."""
    red = (0, 0, 220)
    blue = (220, 80, 0)
    left = _box(10.0, 10.0, 60.0, 120.0)
    right = _box(80.0, 10.0, 130.0, 120.0)
    frame0 = _frame_with_torso_colors(160, 150, [(left, red), (right, blue)])
    frame1 = _frame_with_torso_colors(160, 150, [(left, blue), (right, red)])
    tracked = [
        [TrackedPerson(1, left), TrackedPerson(2, right)],
        [TrackedPerson(2, left), TrackedPerson(1, right)],
    ]

    labels = label_team_colors_clip(iter([frame0, frame1]), tracked)

    assert labels[0][0].team_id == labels[1][1].team_id
    assert labels[0][1].team_id == labels[1][0].team_id
    assert labels[0][0].team_id != labels[0][1].team_id


def test_extract_torso_lab_mean_inside_box() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[25:50, 25:75] = (255, 128, 64)
    feature = extract_torso_lab_mean(frame, _box(10.0, 10.0, 90.0, 90.0))
    assert feature is not None
    assert feature.shape == (3,)
