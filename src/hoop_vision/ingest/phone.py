"""Phone-clip shooter lock from per-frame person boxes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from hoop_vision.data.schema import DEFAULT_PROCESSED_ROOT, require_path_id

if TYPE_CHECKING:
    from hoop_vision.ingest.broadcast import TrackedPerson
    from hoop_vision.ingest.identity import IdentityLockResult, JerseyVote
    from hoop_vision.ingest.team_color import TeamColorLabel

SHOOTER_TRACK_ID = 1


@dataclass(frozen=True, slots=True)
class PersonBox:
    """Axis-aligned person detection in xyxy coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float | None = None

    def area(self) -> float:
        """Return box area."""
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def contains(self, x: float, y: float) -> bool:
        """Return True when the point lies inside the box, including edges."""
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def as_xyxy(self) -> list[float]:
        """Return [x1, y1, x2, y2]."""
        return [self.x1, self.y1, self.x2, self.y2]

    def iou(self, other: PersonBox) -> float:
        """Return intersection-over-union with another person box."""
        x1 = max(self.x1, other.x1)
        y1 = max(self.y1, other.y1)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = self.area() + other.area() - inter
        if union <= 0.0:
            return 0.0
        return inter / union


@dataclass(slots=True)
class PhoneTrack:
    """Per-frame locked shooter boxes and track ids."""

    boxes: list[PersonBox]
    track_ids: list[int]
    identity: IdentityLockResult | None = None


def lock_phone_shooter(
    detections: Sequence[Sequence[PersonBox]],
    *,
    click_xy: tuple[float, float] | None = None,
    click_frame: int = 0,
    jersey_number: int | None = None,
    tracked_frames: Sequence[Sequence[TrackedPerson]] | None = None,
    per_frame_team_labels: Sequence[Sequence[TeamColorLabel]] | None = None,
    per_frame_jersey_reads: Sequence[Sequence[JerseyVote | None]] | None = None,
    model_root: str | None = None,
) -> PhoneTrack:
    """Lock one shooter using tracker ids, jersey reads, and team color cues."""
    from hoop_vision.ingest.identity import lock_shooter_identity

    if not detections:
        raise ValueError("detections must include at least one frame")
    if tracked_frames is None:
        from hoop_vision.ingest.broadcast import track_people

        frames = track_people(detections)
    else:
        frames = tracked_frames
    identity = lock_shooter_identity(
        frames,
        click_xy=click_xy,
        click_frame=click_frame,
        jersey_number=jersey_number,
        per_frame_team_labels=per_frame_team_labels,
        per_frame_jersey_reads=per_frame_jersey_reads,
        model_root=model_root,
    )
    return PhoneTrack(
        boxes=identity.boxes,
        track_ids=[SHOOTER_TRACK_ID for _ in identity.boxes],
        identity=identity,
    )


def save_phone_track(
    shot_id: str,
    run_id: str,
    track: PhoneTrack,
    *,
    processed_root: Path | None = None,
) -> Path:
    """Write optional track.json for a phone lock run."""
    return save_track_sidecar(
        shot_id,
        run_id,
        track.boxes,
        track.track_ids,
        source_type="phone",
        processed_root=processed_root,
    )


def load_phone_track(
    shot_id: str,
    run_id: str,
    *,
    processed_root: Path | None = None,
) -> PhoneTrack:
    """Read track.json for a phone lock run."""
    boxes, track_ids, _extras = load_track_sidecar(
        shot_id,
        run_id,
        processed_root=processed_root,
    )
    return PhoneTrack(boxes=boxes, track_ids=track_ids)


def save_track_sidecar(
    shot_id: str,
    run_id: str,
    boxes: Sequence[PersonBox],
    track_ids: Sequence[int],
    *,
    source_type: str,
    processed_root: Path | None = None,
    jersey_number: int | None = None,
    identity_uncertain: Sequence[bool] | None = None,
    team_color: str | None = None,
    model_hashes: dict[str, str] | None = None,
    jersey_reads: Sequence[Sequence[int | None]] | None = None,
    team_labels: Sequence[Sequence[int | None]] | None = None,
) -> Path:
    """Write optional track.json for a phone or broadcast lock run."""
    shot_id = require_path_id(shot_id, "shot_id")
    run_id = require_path_id(run_id, "run_id")
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    run_dir = root / shot_id / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "track.json"
    payload: dict[str, object] = {
        "shot_id": shot_id,
        "run_id": run_id,
        "source_type": source_type,
        "boxes": [box.as_xyxy() for box in boxes],
        "track_ids": list(track_ids),
    }
    if jersey_number is not None:
        payload["jersey_number"] = jersey_number
    if identity_uncertain is not None:
        payload["identity_uncertain"] = list(identity_uncertain)
    if team_color is not None:
        payload["team_color"] = team_color
    if model_hashes:
        payload["model_hashes"] = dict(model_hashes)
    if jersey_reads is not None:
        payload["jersey_reads"] = [list(frame) for frame in jersey_reads]
    if team_labels is not None:
        payload["team_labels"] = [list(frame) for frame in team_labels]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_track_sidecar(
    shot_id: str,
    run_id: str,
    *,
    processed_root: Path | None = None,
) -> tuple[list[PersonBox], list[int], dict[str, object]]:
    """Read boxes, track ids, and optional identity fields from track.json."""
    shot_id = require_path_id(shot_id, "shot_id")
    run_id = require_path_id(run_id, "run_id")
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    path = root / shot_id / run_id / "track.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    boxes = [PersonBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]) for box in payload["boxes"]]
    track_ids = [int(track_id) for track_id in payload["track_ids"]]
    extras: dict[str, object] = {}
    if "jersey_number" in payload:
        extras["jersey_number"] = int(payload["jersey_number"])
    if "identity_uncertain" in payload:
        extras["identity_uncertain"] = [bool(flag) for flag in payload["identity_uncertain"]]
    if "team_color" in payload:
        extras["team_color"] = str(payload["team_color"])
    if "model_hashes" in payload and isinstance(payload["model_hashes"], dict):
        extras["model_hashes"] = {
            str(key): str(value) for key, value in payload["model_hashes"].items()
        }
    if "jersey_reads" in payload:
        extras["jersey_reads"] = payload["jersey_reads"]
    if "team_labels" in payload:
        extras["team_labels"] = payload["team_labels"]
    return boxes, track_ids, extras
