"""Phone-clip shooter lock from per-frame person boxes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hoop_vision.data.schema import DEFAULT_PROCESSED_ROOT, require_path_id

IOU_FOLLOW_MIN = 0.1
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


def lock_phone_shooter(
    detections: Sequence[Sequence[PersonBox]],
    *,
    click_xy: tuple[float, float] | None = None,
    click_frame: int = 0,
) -> PhoneTrack:
    """Lock one shooter, then follow that person by IoU on later frames."""
    if not detections:
        raise ValueError("detections must include at least one frame")

    start_index, chosen = _initial_lock(detections, click_xy, click_frame)
    locked: list[PersonBox] = [chosen] * len(detections)
    previous = chosen
    for frame_index in range(start_index + 1, len(detections)):
        previous = _follow_box(previous, detections[frame_index])
        locked[frame_index] = previous
    return PhoneTrack(
        boxes=locked,
        track_ids=[SHOOTER_TRACK_ID for _ in detections],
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
    boxes, track_ids = load_track_sidecar(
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
) -> Path:
    """Write optional track.json for a phone or broadcast lock run."""
    shot_id = require_path_id(shot_id, "shot_id")
    run_id = require_path_id(run_id, "run_id")
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    run_dir = root / shot_id / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "track.json"
    payload = {
        "shot_id": shot_id,
        "run_id": run_id,
        "source_type": source_type,
        "boxes": [box.as_xyxy() for box in boxes],
        "track_ids": list(track_ids),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_track_sidecar(
    shot_id: str,
    run_id: str,
    *,
    processed_root: Path | None = None,
) -> tuple[list[PersonBox], list[int]]:
    """Read boxes and track ids from optional track.json."""
    shot_id = require_path_id(shot_id, "shot_id")
    run_id = require_path_id(run_id, "run_id")
    root = DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
    path = root / shot_id / run_id / "track.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    boxes = [
        PersonBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]) for box in payload["boxes"]
    ]
    track_ids = [int(track_id) for track_id in payload["track_ids"]]
    return boxes, track_ids


def _initial_lock(
    detections: Sequence[Sequence[PersonBox]],
    click_xy: tuple[float, float] | None,
    click_frame: int,
) -> tuple[int, PersonBox]:
    if click_xy is not None:
        if click_frame < 0 or click_frame >= len(detections):
            raise ValueError("click_frame is out of range")
        return click_frame, _box_under_click(detections[click_frame], click_xy)

    for frame_index, frame_boxes in enumerate(detections):
        if frame_boxes:
            return frame_index, max(frame_boxes, key=lambda box: box.area())
    raise ValueError("detections contain no person boxes")


def _box_under_click(frame_boxes: Sequence[PersonBox], click_xy: tuple[float, float]) -> PersonBox:
    click_x, click_y = click_xy
    hits = [box for box in frame_boxes if box.contains(click_x, click_y)]
    if not hits:
        raise ValueError("click missed every person box")
    return min(hits, key=lambda box: box.area())


def _follow_box(previous: PersonBox, frame_boxes: Sequence[PersonBox]) -> PersonBox:
    if not frame_boxes:
        return previous
    best = max(frame_boxes, key=previous.iou)
    if previous.iou(best) < IOU_FOLLOW_MIN:
        return previous
    return best
