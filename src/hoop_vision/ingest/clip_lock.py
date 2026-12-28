"""Detect, lock, and crop the shooter across a clip."""

from __future__ import annotations

import numpy as np

from hoop_vision.ingest.broadcast import lock_broadcast_shooter, track_people
from hoop_vision.ingest.crop import crop_shooter_boxes
from hoop_vision.ingest.detect import (
    BallBox,
    BasketballDetector,
    detect_ball_frame,
    detect_frame,
    detect_people_frame,
    load_basketball_detector,
)
from hoop_vision.ingest.identity import JerseyVote
from hoop_vision.ingest.jersey import read_jersey_number, try_load_jersey_reader
from hoop_vision.ingest.phone import PersonBox, lock_phone_shooter
from hoop_vision.ingest.team_color import label_team_colors_clip
from hoop_vision.ingest.track import track_players
from hoop_vision.ingest.tracked import TrackedPerson


def lock_and_crop_frames(
    frames: list[np.ndarray],
    source_type: str,
    frame_width: int,
    frame_height: int,
    *,
    click_xy: tuple[float, float] | None = None,
    click_frame: int = 0,
    jersey_number: int | None = None,
    detector: BasketballDetector | None = None,
) -> list[PersonBox]:
    """Detect, lock, and crop the shooter across a clip."""
    loaded = detector if detector is not None else load_basketball_detector()
    detections, balls, tracked = _collect_tracks(frames, loaded, source_type)
    team_labels = label_team_colors_clip(frames, tracked)
    jersey_reads = _collect_jersey_reads(frames, tracked, jersey_number=jersey_number)
    if source_type == "broadcast":
        locked = lock_broadcast_shooter(
            detections,
            balls,
            click_xy=click_xy,
            click_frame=click_frame,
            jersey_number=jersey_number,
            tracked_frames=tracked,
            per_frame_team_labels=team_labels,
            per_frame_jersey_reads=jersey_reads,
        ).boxes
    else:
        locked = lock_phone_shooter(
            detections,
            click_xy=click_xy,
            click_frame=click_frame,
            jersey_number=jersey_number,
            tracked_frames=tracked,
            per_frame_team_labels=team_labels,
            per_frame_jersey_reads=jersey_reads,
        ).boxes
    return crop_shooter_boxes(locked, frame_width, frame_height)


def _collect_tracks(
    frames: list[np.ndarray],
    detector: BasketballDetector,
    source_type: str,
) -> tuple[list[list[PersonBox]], list[BallBox | None], list[list[TrackedPerson]]]:
    balls: list[BallBox | None] = []
    if _player_model_can_track(detector):
        tracked = track_players(frames, detector)
        detections = [[person.box for person in frame] for frame in tracked]
        if source_type == "broadcast":
            balls = [detect_ball_frame(detector, frame) for frame in frames]
        return detections, balls, tracked

    detections: list[list[PersonBox]] = []
    for frame in frames:
        if source_type == "broadcast":
            people, ball = detect_frame(detector, frame)
            balls.append(ball)
        else:
            people = detect_people_frame(detector, frame)
        detections.append(people)
    return detections, balls, track_people(detections)


def _collect_jersey_reads(
    frames: list[np.ndarray],
    tracked_frames: list[list[TrackedPerson]],
    *,
    jersey_number: int | None,
) -> list[list[JerseyVote | None]] | None:
    reader = try_load_jersey_reader()
    if reader is None:
        return None
    reads: list[list[JerseyVote | None]] = []
    for frame, tracked in zip(frames, tracked_frames, strict=True):
        frame_reads: list[JerseyVote | None] = []
        for person in tracked:
            number, confidence = read_jersey_number(reader, frame, person.box)
            frame_reads.append(JerseyVote(number=number, confidence=confidence))
        reads.append(frame_reads)
    return reads


def _player_model_can_track(detector: BasketballDetector) -> bool:
    player_model = getattr(detector, "player_model", None)
    return callable(getattr(player_model, "track", None))
