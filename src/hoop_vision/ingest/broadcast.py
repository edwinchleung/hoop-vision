"""Broadcast shooter lock from tracked players and a ball-near-hands heuristic."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hoop_vision.ingest.detect import BallBox
from hoop_vision.ingest.phone import PersonBox, load_track_sidecar, save_track_sidecar

HANDS_DISTANCE_HEIGHT_FACTOR = 1.25
IOU_MATCH_MIN = 0.1
SHOOTER_TRACK_ID = 1


@dataclass(frozen=True, slots=True)
class TrackedPerson:
    """One person box with a stable tracker id."""

    track_id: int
    box: PersonBox


@dataclass(slots=True)
class BroadcastTrack:
    """Per-frame locked shooter boxes and track ids."""

    boxes: list[PersonBox]
    track_ids: list[int]


def track_people(
    detections: Sequence[Sequence[PersonBox]],
) -> list[list[TrackedPerson]]:
    """Assign stable integer ids to person boxes across frames by IoU."""
    tracked_frames: list[list[TrackedPerson]] = []
    previous: list[TrackedPerson] = []
    next_id = 1
    for frame_boxes in detections:
        assigned, next_id = _assign_frame_ids(previous, frame_boxes, next_id)
        tracked_frames.append(assigned)
        previous = assigned
    return tracked_frames


def lock_broadcast_shooter(
    detections: Sequence[Sequence[PersonBox]],
    balls: Sequence[BallBox | None],
    *,
    click_xy: tuple[float, float] | None = None,
    click_frame: int = 0,
) -> BroadcastTrack:
    """Lock one shooter by ball proximity or click, then follow that track id."""
    if not detections:
        raise ValueError("detections must include at least one frame")
    if len(balls) != len(detections):
        raise ValueError("balls must include one entry per frame")
    if click_frame < 0 or click_frame >= len(detections):
        raise ValueError("click_frame is out of range")

    tracked = track_people(detections)
    chosen = _select_shooter(tracked[click_frame], balls[click_frame], click_xy)
    locked: list[PersonBox] = [chosen.box] * len(detections)
    previous = chosen.box
    for frame_index in range(click_frame + 1, len(detections)):
        previous = _box_for_track(tracked[frame_index], chosen.track_id, previous)
        locked[frame_index] = previous
    return BroadcastTrack(
        boxes=locked,
        track_ids=[SHOOTER_TRACK_ID for _ in detections],
    )


def save_broadcast_track(
    shot_id: str,
    run_id: str,
    track: BroadcastTrack,
    *,
    processed_root: Path | None = None,
) -> Path:
    """Write optional track.json for a broadcast lock run."""
    return save_track_sidecar(
        shot_id,
        run_id,
        track.boxes,
        track.track_ids,
        source_type="broadcast",
        processed_root=processed_root,
    )


def load_broadcast_track(
    shot_id: str,
    run_id: str,
    *,
    processed_root: Path | None = None,
) -> BroadcastTrack:
    """Read track.json for a broadcast lock run."""
    boxes, track_ids = load_track_sidecar(
        shot_id,
        run_id,
        processed_root=processed_root,
    )
    return BroadcastTrack(boxes=boxes, track_ids=track_ids)


def _select_shooter(
    frame_tracks: Sequence[TrackedPerson],
    ball: BallBox | None,
    click_xy: tuple[float, float] | None,
) -> TrackedPerson:
    if click_xy is not None:
        return _track_under_click(frame_tracks, click_xy)
    if ball is None or not frame_tracks:
        raise ValueError("auto lock is unsure; a click is required")
    closest = min(frame_tracks, key=lambda person: _ball_distance(person.box, ball))
    distance = _ball_distance(closest.box, ball)
    if distance > HANDS_DISTANCE_HEIGHT_FACTOR * _box_height(closest.box):
        raise ValueError("auto lock is unsure; a click is required")
    return closest


def _track_under_click(
    frame_tracks: Sequence[TrackedPerson],
    click_xy: tuple[float, float],
) -> TrackedPerson:
    click_x, click_y = click_xy
    hits = [person for person in frame_tracks if person.box.contains(click_x, click_y)]
    if not hits:
        raise ValueError("click missed every person box")
    return min(hits, key=lambda person: person.box.area())


def _box_for_track(
    frame_tracks: Sequence[TrackedPerson],
    track_id: int,
    previous: PersonBox,
) -> PersonBox:
    for person in frame_tracks:
        if person.track_id == track_id:
            return person.box
    return previous


def _assign_frame_ids(
    previous: Sequence[TrackedPerson],
    frame_boxes: Sequence[PersonBox],
    next_id: int,
) -> tuple[list[TrackedPerson], int]:
    matches = _greedy_iou_matches(previous, frame_boxes)
    assigned: list[TrackedPerson | None] = [None] * len(frame_boxes)
    for prev_index, det_index in matches:
        assigned[det_index] = TrackedPerson(
            track_id=previous[prev_index].track_id,
            box=frame_boxes[det_index],
        )
    result: list[TrackedPerson] = []
    for det_index, person in enumerate(assigned):
        if person is None:
            result.append(TrackedPerson(track_id=next_id, box=frame_boxes[det_index]))
            next_id += 1
        else:
            result.append(person)
    return result, next_id


def _greedy_iou_matches(
    previous: Sequence[TrackedPerson],
    frame_boxes: Sequence[PersonBox],
) -> list[tuple[int, int]]:
    candidates: list[tuple[float, int, int]] = []
    for prev_index, prior in enumerate(previous):
        for det_index, box in enumerate(frame_boxes):
            iou = prior.box.iou(box)
            if iou >= IOU_MATCH_MIN:
                candidates.append((iou, prev_index, det_index))
    candidates.sort(reverse=True)
    used_prev: set[int] = set()
    used_det: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, prev_index, det_index in candidates:
        if prev_index in used_prev or det_index in used_det:
            continue
        used_prev.add(prev_index)
        used_det.add(det_index)
        matches.append((prev_index, det_index))
    return matches


def _ball_distance(box: PersonBox, ball: BallBox) -> float:
    box_x = (box.x1 + box.x2) / 2.0
    box_y = (box.y1 + box.y2) / 2.0
    ball_x, ball_y = ball.center()
    return math.hypot(box_x - ball_x, box_y - ball_y)


def _box_height(box: PersonBox) -> float:
    return max(0.0, box.y2 - box.y1)
