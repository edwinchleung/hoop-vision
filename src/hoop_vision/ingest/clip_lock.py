"""Detect, lock, and crop the shooter across a clip."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.ingest.broadcast import BroadcastTrack, lock_broadcast_shooter, track_people
from hoop_vision.ingest.crop import crop_shooter_boxes
from hoop_vision.ingest.detect import (
    BallBox,
    BasketballDetector,
    detect_ball_frame,
    detect_frame,
    detect_people_frame,
    load_basketball_detector,
)
from hoop_vision.ingest.frames import FrameSource, close_frame_iterator, open_frame_source
from hoop_vision.ingest.identity import JerseyVote
from hoop_vision.ingest.jersey import (
    read_jersey_number,
    resolve_jersey_weights,
    try_load_jersey_reader,
)
from hoop_vision.ingest.phone import PersonBox, PhoneTrack, lock_phone_shooter, save_track_sidecar
from hoop_vision.ingest.team_color import (
    TeamColorLabel,
    _align_team_labels,
    extract_torso_lab_mean,
    label_team_colors_frame,
)
from hoop_vision.ingest.track import (
    player_reid_weights_path,
    resolve_tracker_config,
    track_players_on_frame,
)
from hoop_vision.ingest.tracked import TrackedPerson
from hoop_vision.versioning import file_sha256


@dataclass(frozen=True, slots=True)
class ShooterLockSnapshot:
    """Locked shooter track metadata for optional track.json persistence."""

    shooter_boxes: list[PersonBox]
    track_ids: list[int]
    source_type: str
    jersey_number: int | None = None
    identity_uncertain: tuple[bool, ...] | None = None
    team_color: str | None = None
    model_hashes: dict[str, str] | None = None
    jersey_reads: tuple[tuple[int | None, ...], ...] | None = None
    team_labels: tuple[tuple[int | None, ...], ...] | None = None


@dataclass(frozen=True, slots=True)
class ClipLockResult:
    """Crop boxes plus optional shooter lock snapshot."""

    crop_boxes: list[PersonBox]
    snapshot: ShooterLockSnapshot | None


def lock_and_crop_frames(
    frames: FrameSource | Iterable[np.ndarray],
    source_type: str,
    frame_width: int,
    frame_height: int,
    *,
    click_xy: tuple[float, float] | None = None,
    click_frame: int = 0,
    jersey_number: int | None = None,
    team_color: str | None = None,
    detector: BasketballDetector | None = None,
) -> list[PersonBox]:
    """Detect, lock, and crop the shooter across a clip."""
    result = lock_clip(
        frames,
        source_type,
        frame_width,
        frame_height,
        click_xy=click_xy,
        click_frame=click_frame,
        jersey_number=jersey_number,
        team_color=team_color,
        detector=detector,
    )
    return result.crop_boxes


def lock_clip(
    frames: FrameSource | Iterable[np.ndarray],
    source_type: str,
    frame_width: int,
    frame_height: int,
    *,
    click_xy: tuple[float, float] | None = None,
    click_frame: int = 0,
    jersey_number: int | None = None,
    team_color: str | None = None,
    detector: BasketballDetector | None = None,
) -> ClipLockResult:
    """Detect, lock, crop, and return optional shooter lock metadata."""
    loaded = detector if detector is not None else load_basketball_detector()
    detections, balls, tracked, team_labels, jersey_reads = _collect_lock_metadata(
        frames,
        loaded,
        source_type,
    )
    if source_type == "broadcast":
        track = lock_broadcast_shooter(
            detections,
            balls,
            click_xy=click_xy,
            click_frame=click_frame,
            jersey_number=jersey_number,
            tracked_frames=tracked,
            per_frame_team_labels=team_labels,
            per_frame_jersey_reads=jersey_reads,
        )
    else:
        track = lock_phone_shooter(
            detections,
            click_xy=click_xy,
            click_frame=click_frame,
            jersey_number=jersey_number,
            tracked_frames=tracked,
            per_frame_team_labels=team_labels,
            per_frame_jersey_reads=jersey_reads,
        )
    locked = track.boxes
    crop_boxes = crop_shooter_boxes(locked, frame_width, frame_height)
    snapshot = _snapshot_from_track(
        track,
        source_type=source_type,
        jersey_number=jersey_number,
        team_color=team_color,
    )
    return ClipLockResult(crop_boxes=crop_boxes, snapshot=snapshot)


def save_shooter_lock_snapshot(
    shot_id: str,
    run_id: str,
    snapshot: ShooterLockSnapshot,
    *,
    processed_root: Path | None = None,
) -> Path:
    """Persist shooter lock boxes for one processed run."""
    return save_track_sidecar(
        shot_id,
        run_id,
        snapshot.shooter_boxes,
        snapshot.track_ids,
        source_type=snapshot.source_type,
        processed_root=processed_root,
        jersey_number=snapshot.jersey_number,
        identity_uncertain=snapshot.identity_uncertain,
        team_color=snapshot.team_color,
        model_hashes=snapshot.model_hashes,
        jersey_reads=snapshot.jersey_reads,
        team_labels=snapshot.team_labels,
    )


def _snapshot_from_track(
    track: PhoneTrack | BroadcastTrack,
    *,
    source_type: str,
    jersey_number: int | None,
    team_color: str | None,
) -> ShooterLockSnapshot:
    uncertain: tuple[bool, ...] | None = None
    jersey_reads: tuple[tuple[int | None, ...], ...] | None = None
    team_labels: tuple[tuple[int | None, ...], ...] | None = None
    if track.identity is not None:
        uncertain = tuple(track.identity.metadata.identity_uncertain)
        jersey_reads = tuple(
            tuple(None if read is None else read.number for read in frame)
            for frame in track.identity.metadata.jersey_reads
        )
        team_labels = tuple(
            tuple(label.team_id for label in frame) for frame in track.identity.metadata.team_labels
        )
    return ShooterLockSnapshot(
        shooter_boxes=track.boxes,
        track_ids=track.track_ids,
        source_type=source_type,
        jersey_number=jersey_number,
        identity_uncertain=uncertain,
        team_color=team_color,
        model_hashes=_identity_model_hashes() or None,
        jersey_reads=jersey_reads,
        team_labels=team_labels,
    )


def _identity_model_hashes() -> dict[str, str]:
    """Return content hashes for local ReID and jersey weights when those files exist."""
    hashes: dict[str, str] = {}
    reid_path = player_reid_weights_path()
    if reid_path.is_file():
        hashes["reid"] = file_sha256(reid_path)
    try:
        jersey_path = resolve_jersey_weights()
    except FileNotFoundError:
        return hashes
    hashes["jersey"] = file_sha256(jersey_path)
    return hashes


def _collect_lock_metadata(
    frames: FrameSource | Iterable[np.ndarray],
    detector: BasketballDetector,
    source_type: str,
) -> tuple[
    list[list[PersonBox]],
    list[BallBox | None],
    list[list[TrackedPerson]],
    list[list[TeamColorLabel]],
    list[list[JerseyVote | None]] | None,
]:
    """Decode once and keep tracks, balls, team labels, and jersey votes."""
    can_track = _player_model_can_track(detector)
    tracker = resolve_tracker_config() if can_track else ""
    reader = try_load_jersey_reader()
    detections: list[list[PersonBox]] = []
    balls: list[BallBox | None] = []
    tracked: list[list[TrackedPerson]] = []
    raw_labels: list[list[TeamColorLabel]] = []
    features: list[list[np.ndarray | None]] = []
    jersey_reads: list[list[JerseyVote | None]] | None = [] if reader is not None else None
    frame_iter = open_frame_source(frames)
    try:
        for index, frame in enumerate(frame_iter):
            if can_track:
                frame_tracks = track_players_on_frame(
                    detector.player_model,
                    frame,
                    persist=index > 0,
                    tracker=tracker,
                )
                frame_tracks = _union_untracked_detections(
                    frame_tracks,
                    detect_people_frame(detector, frame),
                )
                if source_type == "broadcast":
                    balls.append(detect_ball_frame(detector, frame))
            else:
                if source_type == "broadcast":
                    people, ball = detect_frame(detector, frame)
                    balls.append(ball)
                else:
                    people = detect_people_frame(detector, frame)
                detections.append(people)
                frame_tracks = track_people(detections)[-1]
            tracked.append(frame_tracks)
            if can_track:
                detections.append([person.box for person in frame_tracks])
            boxes = [person.box for person in frame_tracks]
            raw_labels.append(label_team_colors_frame(frame, boxes))
            features.append([extract_torso_lab_mean(frame, box) for box in boxes])
            if reader is not None and jersey_reads is not None:
                jersey_reads.append(_jersey_votes_for_frame(reader, frame, frame_tracks))
    finally:
        close_frame_iterator(frame_iter)
    team_labels = _align_team_labels(raw_labels, features)
    return detections, balls, tracked, team_labels, jersey_reads


def _union_untracked_detections(
    tracked: list[TrackedPerson],
    detections: list[PersonBox],
) -> list[TrackedPerson]:
    """Keep detector boxes the tracker omitted so click and player counts stay complete."""
    merged = list(tracked)
    next_temp_id = -1
    if merged:
        next_temp_id = min(person.track_id for person in merged) - 1
    for box in detections:
        if any(person.box.iou(box) >= 0.5 for person in merged):
            continue
        merged.append(TrackedPerson(track_id=next_temp_id, box=box))
        next_temp_id -= 1
    return merged


def _collect_jersey_reads(
    frames: FrameSource | Iterable[np.ndarray],
    tracked_frames: list[list[TrackedPerson]],
) -> list[list[JerseyVote | None]] | None:
    reader = try_load_jersey_reader()
    if reader is None:
        return None
    reads: list[list[JerseyVote | None]] = []
    frame_iter = open_frame_source(frames)
    try:
        for frame, tracked in zip(frame_iter, tracked_frames, strict=True):
            reads.append(_jersey_votes_for_frame(reader, frame, tracked))
    finally:
        close_frame_iterator(frame_iter)
    return reads


def _jersey_votes_for_frame(
    reader: object,
    frame: np.ndarray,
    tracked: list[TrackedPerson],
) -> list[JerseyVote | None]:
    frame_reads: list[JerseyVote | None] = []
    for person in tracked:
        number, confidence = read_jersey_number(reader, frame, person.box)
        frame_reads.append(JerseyVote(number=number, confidence=confidence))
    return frame_reads


def _player_model_can_track(detector: BasketballDetector) -> bool:
    player_model = getattr(detector, "player_model", None)
    return callable(getattr(player_model, "track", None))
