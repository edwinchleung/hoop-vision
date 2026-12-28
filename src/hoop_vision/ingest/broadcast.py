"""Broadcast shooter lock from tracked players and a ball-near-hands heuristic."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from hoop_vision.ingest.detect import BallBox
from hoop_vision.ingest.identity import (
    SHOOTER_OUTPUT_TRACK_ID,
    IdentityLockResult,
    JerseyVote,
    lock_shooter_identity,
)
from hoop_vision.ingest.phone import PersonBox, load_track_sidecar, save_track_sidecar
from hoop_vision.ingest.team_color import TeamColorLabel
from hoop_vision.ingest.tracked import TrackedPerson

HANDS_DISTANCE_HEIGHT_FACTOR = 1.25
IOU_MATCH_MIN = 0.1
SHOOTER_TRACK_ID = SHOOTER_OUTPUT_TRACK_ID


@dataclass(slots=True)
class BroadcastTrack:
    """Per-frame locked shooter boxes and track ids."""

    boxes: list[PersonBox]
    track_ids: list[int]
    identity: IdentityLockResult | None = None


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
    jersey_number: int | None = None,
    tracked_frames: Sequence[Sequence[TrackedPerson]] | None = None,
    per_frame_team_labels: Sequence[Sequence[TeamColorLabel]] | None = None,
    per_frame_jersey_reads: Sequence[Sequence[JerseyVote | None]] | None = None,
    model_root: str | None = None,
) -> BroadcastTrack:
    """Lock one shooter with identity fusion and optional ball-near-hands seed."""
    if not detections:
        raise ValueError("detections must include at least one frame")
    if len(balls) != len(detections):
        raise ValueError("balls must include one entry per frame")
    if click_frame < 0 or click_frame >= len(detections):
        raise ValueError("click_frame is out of range")

    tracked = tracked_frames if tracked_frames is not None else track_people(detections)
    ball_seed: Callable[[int], TrackedPerson] | None = None
    if click_xy is None and jersey_number is None:

        def ball_seed(frame_index: int) -> TrackedPerson:
            return _select_ball_seed(tracked[frame_index], balls[frame_index])

    identity = lock_shooter_identity(
        tracked,
        click_xy=click_xy,
        click_frame=click_frame,
        jersey_number=jersey_number,
        per_frame_team_labels=per_frame_team_labels,
        per_frame_jersey_reads=per_frame_jersey_reads,
        ball_seed=ball_seed,
        model_root=model_root,
    )
    return BroadcastTrack(
        boxes=identity.boxes,
        track_ids=[SHOOTER_TRACK_ID for _ in identity.boxes],
        identity=identity,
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
    boxes, track_ids, _extras = load_track_sidecar(
        shot_id,
        run_id,
        processed_root=processed_root,
    )
    return BroadcastTrack(boxes=boxes, track_ids=track_ids)


def _select_ball_seed(
    frame_tracks: Sequence[TrackedPerson],
    ball: BallBox | None,
) -> TrackedPerson:
    if ball is None or not frame_tracks:
        raise ValueError("auto lock is unsure; a click is required")
    closest = min(frame_tracks, key=lambda person: _ball_distance(person.box, ball))
    distance = _ball_distance(closest.box, ball)
    if distance > HANDS_DISTANCE_HEIGHT_FACTOR * _box_height(closest.box):
        raise ValueError("auto lock is unsure; a click is required")
    return closest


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
