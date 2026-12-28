"""Fuse tracker ids with jersey reads and team color for shooter lock."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from hoop_vision.ingest.jersey import resolve_jersey_weights
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.ingest.team_color import TeamColorLabel
from hoop_vision.ingest.tracked import TrackedPerson

SHOOTER_OUTPUT_TRACK_ID = 1
HIGH_JERSEY_CONFIDENCE = 0.5
REACQUIRE_IOU_MIN = 0.1


class IdentityConflictError(ValueError):
    """Click and jersey cues disagree on the shooter."""


@dataclass(frozen=True, slots=True)
class JerseyVote:
    """Jersey read aligned with one tracked person on one frame."""

    number: int | None
    confidence: float


@dataclass(slots=True)
class IdentityMetadata:
    """Per-frame identity fusion diagnostics."""

    jersey_reads: list[list[JerseyVote | None]]
    team_labels: list[list[TeamColorLabel]]
    identity_uncertain: list[bool]


@dataclass(slots=True)
class IdentityLockResult:
    """Locked shooter boxes and fusion metadata."""

    boxes: list[PersonBox]
    locked_tracker_ids: list[int]
    metadata: IdentityMetadata


def lock_shooter_identity(
    tracked_frames: Sequence[Sequence[TrackedPerson]],
    *,
    click_xy: tuple[float, float] | None = None,
    click_frame: int = 0,
    jersey_number: int | None = None,
    per_frame_team_labels: Sequence[Sequence[TeamColorLabel]] | None = None,
    per_frame_jersey_reads: Sequence[Sequence[JerseyVote | None]] | None = None,
    ball_seed: Callable[[int], TrackedPerson] | None = None,
    model_root: str | None = None,
) -> IdentityLockResult:
    """Lock one shooter track using click, jersey, team color, and tracker ids."""
    if not tracked_frames:
        raise ValueError("tracked_frames must include at least one frame")
    if click_frame < 0 or click_frame >= len(tracked_frames):
        raise ValueError("click_frame is out of range")
    if jersey_number is not None and not 0 <= jersey_number <= 99:
        raise ValueError("jersey_number must be between 0 and 99")
    if jersey_number is not None and (
        per_frame_jersey_reads is None or _reads_are_empty(per_frame_jersey_reads)
    ):
        resolve_jersey_weights(model_root)

    team_labels = _normalize_team_labels(tracked_frames, per_frame_team_labels)
    jersey_reads = _normalize_jersey_reads(tracked_frames, per_frame_jersey_reads)

    seed, seed_frame = _select_seed(
        tracked_frames,
        team_labels,
        jersey_reads,
        click_xy=click_xy,
        click_frame=click_frame,
        jersey_number=jersey_number,
        ball_seed=ball_seed,
    )
    locked_tracker_id = seed.track_id
    locked_team = _team_at_index(team_labels[seed_frame], tracked_frames[seed_frame], seed)

    boxes: list[PersonBox] = [seed.box for _ in tracked_frames]
    locked_ids: list[int] = [locked_tracker_id for _ in tracked_frames]
    uncertain: list[bool] = [False for _ in tracked_frames]
    boxes[seed_frame] = seed.box
    locked_ids[seed_frame] = locked_tracker_id

    previous = seed.box
    for frame_index in range(seed_frame + 1, len(tracked_frames)):
        box, track_id, frame_uncertain = _follow_identity(
            locked_tracker_id,
            locked_team,
            jersey_number,
            tracked_frames[frame_index],
            team_labels[frame_index],
            jersey_reads[frame_index],
            previous,
        )
        boxes[frame_index] = box
        locked_ids[frame_index] = track_id
        uncertain[frame_index] = frame_uncertain
        locked_tracker_id = track_id
        previous = box

    previous = seed.box
    locked_tracker_id = seed.track_id
    for frame_index in range(seed_frame - 1, -1, -1):
        box, track_id, frame_uncertain = _follow_identity(
            locked_tracker_id,
            locked_team,
            jersey_number,
            tracked_frames[frame_index],
            team_labels[frame_index],
            jersey_reads[frame_index],
            previous,
        )
        boxes[frame_index] = box
        locked_ids[frame_index] = track_id
        uncertain[frame_index] = frame_uncertain
        locked_tracker_id = track_id
        previous = box

    metadata = IdentityMetadata(
        jersey_reads=jersey_reads,
        team_labels=team_labels,
        identity_uncertain=uncertain,
    )
    return IdentityLockResult(boxes=boxes, locked_tracker_ids=locked_ids, metadata=metadata)


def _reads_are_empty(reads: Sequence[Sequence[JerseyVote | None]]) -> bool:
    return all(read is None for frame in reads for read in frame)


def _normalize_team_labels(
    tracked_frames: Sequence[Sequence[TrackedPerson]],
    labels: Sequence[Sequence[TeamColorLabel]] | None,
) -> list[list[TeamColorLabel]]:
    if labels is None:
        return [[TeamColorLabel(team_id=None) for _ in frame] for frame in tracked_frames]
    if len(labels) != len(tracked_frames):
        raise ValueError("per_frame_team_labels must have one entry per frame")
    normalized: list[list[TeamColorLabel]] = []
    for frame_index, frame in enumerate(tracked_frames):
        frame_labels = list(labels[frame_index])
        if len(frame_labels) != len(frame):
            raise ValueError("per_frame_team_labels must align with tracked people per frame")
        normalized.append(frame_labels)
    return normalized


def _normalize_jersey_reads(
    tracked_frames: Sequence[Sequence[TrackedPerson]],
    reads: Sequence[Sequence[JerseyVote | None]] | None,
) -> list[list[JerseyVote | None]]:
    if reads is None:
        return [[None for _ in frame] for frame in tracked_frames]
    if len(reads) != len(tracked_frames):
        raise ValueError("per_frame_jersey_reads must have one entry per frame")
    normalized: list[list[JerseyVote | None]] = []
    for frame_index, frame in enumerate(tracked_frames):
        frame_reads = list(reads[frame_index])
        if len(frame_reads) != len(frame):
            raise ValueError("per_frame_jersey_reads must align with tracked people per frame")
        normalized.append(frame_reads)
    return normalized


def _select_seed(
    tracked_frames: Sequence[Sequence[TrackedPerson]],
    team_labels: Sequence[Sequence[TeamColorLabel]],
    jersey_reads: Sequence[Sequence[JerseyVote | None]],
    *,
    click_xy: tuple[float, float] | None,
    click_frame: int,
    jersey_number: int | None,
    ball_seed: Callable[[int], TrackedPerson] | None,
) -> tuple[TrackedPerson, int]:
    needs_cue = _needs_identity_cue(tracked_frames)

    chosen: TrackedPerson | None = None
    seed_frame = click_frame
    if click_xy is not None:
        chosen = _track_under_click(tracked_frames[click_frame], click_xy)
    elif jersey_number is not None:
        jersey_seed = _jersey_seed(tracked_frames, jersey_reads, jersey_number)
        if jersey_seed is None:
            raise ValueError("jersey number did not match any visible player")
        chosen, seed_frame = jersey_seed
    elif ball_seed is not None:
        chosen = ball_seed(click_frame)
    elif not needs_cue:
        occupied = _first_occupied_frame(tracked_frames)
        if occupied is None:
            raise ValueError("detections contain no person boxes")
        seed_frame = occupied
        chosen = _largest_track(tracked_frames[seed_frame])
    else:
        raise ValueError("click or jersey number is required when multiple players are visible")

    if chosen is None:
        raise ValueError("could not select an initial shooter")

    if click_xy is not None and jersey_number is not None:
        jersey_track = _track_for_jersey(
            tracked_frames[click_frame],
            jersey_reads[click_frame],
            jersey_number,
        )
        if jersey_track is not None and jersey_track.track_id != chosen.track_id:
            raise IdentityConflictError(
                "click and jersey number select different players; provide a new click or number"
            )
        chosen_read = _read_for_track(
            chosen,
            tracked_frames[click_frame],
            jersey_reads[click_frame],
        )
        if _conflicts_with_jersey(chosen_read, jersey_number):
            raise IdentityConflictError(
                "jersey read conflicts with the clicked player; provide a new click or number"
            )

    return chosen, seed_frame


def _follow_identity(
    locked_tracker_id: int,
    locked_team: int | None,
    jersey_number: int | None,
    frame_tracks: Sequence[TrackedPerson],
    team_labels: Sequence[TeamColorLabel],
    jersey_reads: Sequence[JerseyVote | None],
    previous_box: PersonBox,
) -> tuple[PersonBox, int, bool]:
    candidate = _person_with_track_id(frame_tracks, locked_tracker_id)
    if candidate is not None:
        candidate_index = frame_tracks.index(candidate)
        stolen = _opposite_team(team_labels[candidate_index].team_id, locked_team) or (
            _conflicts_with_jersey(jersey_reads[candidate_index], jersey_number)
        )
        if not stolen:
            return candidate.box, locked_tracker_id, False

    recovered = _reacquire_track(
        frame_tracks,
        team_labels,
        jersey_reads,
        locked_team,
        jersey_number,
        previous_box,
    )
    if recovered is not None:
        return recovered.box, recovered.track_id, True
    return previous_box, locked_tracker_id, True


def _reacquire_track(
    frame_tracks: Sequence[TrackedPerson],
    team_labels: Sequence[TeamColorLabel],
    jersey_reads: Sequence[JerseyVote | None],
    locked_team: int | None,
    jersey_number: int | None,
    previous_box: PersonBox,
) -> TrackedPerson | None:
    if jersey_number is not None:
        match = _track_for_jersey(frame_tracks, jersey_reads, jersey_number)
        if match is not None and not _opposite_team(
            _team_at_index(team_labels, frame_tracks, match),
            locked_team,
        ):
            return match

    same_team: list[TrackedPerson] = []
    for index, person in enumerate(frame_tracks):
        if _opposite_team(team_labels[index].team_id, locked_team):
            continue
        if _conflicts_with_jersey(jersey_reads[index], jersey_number):
            continue
        same_team.append(person)
    if not same_team:
        return None
    best = max(same_team, key=lambda person: previous_box.iou(person.box))
    if previous_box.iou(best.box) < REACQUIRE_IOU_MIN:
        return None
    return best


def _needs_identity_cue(tracked_frames: Sequence[Sequence[TrackedPerson]]) -> bool:
    return any(len(frame) >= 2 for frame in tracked_frames)


def _track_under_click(
    frame_tracks: Sequence[TrackedPerson],
    click_xy: tuple[float, float],
) -> TrackedPerson:
    click_x, click_y = click_xy
    hits = [person for person in frame_tracks if person.box.contains(click_x, click_y)]
    if not hits:
        raise ValueError("click missed every person box")
    return min(hits, key=lambda person: person.box.area())


def _jersey_seed(
    tracked_frames: Sequence[Sequence[TrackedPerson]],
    jersey_reads: Sequence[Sequence[JerseyVote | None]],
    jersey_number: int,
) -> tuple[TrackedPerson, int] | None:
    for frame_index, frame in enumerate(tracked_frames):
        match = _track_for_jersey(frame, jersey_reads[frame_index], jersey_number)
        if match is not None:
            return match, frame_index
    return None


def _first_occupied_frame(
    tracked_frames: Sequence[Sequence[TrackedPerson]],
) -> int | None:
    for frame_index, frame in enumerate(tracked_frames):
        if frame:
            return frame_index
    return None


def _track_for_jersey(
    frame_tracks: Sequence[TrackedPerson],
    jersey_reads: Sequence[JerseyVote | None],
    jersey_number: int,
) -> TrackedPerson | None:
    for index, person in enumerate(frame_tracks):
        read = jersey_reads[index]
        if read is None:
            continue
        if read.confidence >= HIGH_JERSEY_CONFIDENCE and read.number == jersey_number:
            return person
    return None


def _largest_track(frame_tracks: Sequence[TrackedPerson]) -> TrackedPerson | None:
    if not frame_tracks:
        raise ValueError("detections contain no person boxes")
    return max(frame_tracks, key=lambda person: person.box.area())


def _person_with_track_id(
    frame_tracks: Sequence[TrackedPerson],
    track_id: int,
) -> TrackedPerson | None:
    for person in frame_tracks:
        if person.track_id == track_id:
            return person
    return None


def _read_for_track(
    person: TrackedPerson,
    frame_tracks: Sequence[TrackedPerson],
    jersey_reads: Sequence[JerseyVote | None],
) -> JerseyVote | None:
    for index, candidate in enumerate(frame_tracks):
        if candidate.track_id == person.track_id:
            return jersey_reads[index]
    return None


def _team_at_index(
    team_labels: Sequence[TeamColorLabel],
    frame_tracks: Sequence[TrackedPerson],
    person: TrackedPerson,
) -> int | None:
    for index, candidate in enumerate(frame_tracks):
        if candidate.track_id == person.track_id:
            return team_labels[index].team_id
    return None


def _opposite_team(team_id: int | None, locked_team: int | None) -> bool:
    if team_id is None or locked_team is None:
        return False
    return team_id != locked_team


def _conflicts_with_jersey(read: JerseyVote | None, jersey_number: int | None) -> bool:
    if jersey_number is None or read is None:
        return False
    return read.confidence >= HIGH_JERSEY_CONFIDENCE and read.number != jersey_number
