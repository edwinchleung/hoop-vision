"""Ultralytics BoT-SORT / ByteTrack wrapper for basketball player detections."""

from __future__ import annotations

import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from hoop_vision.ingest.detect import (
    PLAYER_CLASS_NAMES,
    BasketballDetector,
    _as_numpy,
    _class_name,
    _keep_class,
    _should_merge_players,
    _union_boxes,
    resolve_model_root,
)
from hoop_vision.ingest.frames import FrameSource, close_frame_iterator, open_frame_source
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.ingest.tracked import TrackedPerson

PLAYER_REID_WEIGHTS_NAME = "player-reid.onnx"
BYTE_TRACK_TRACKER = "bytetrack.yaml"

_BOTSORT_DEFAULTS = """\
tracker_type: botsort
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.25
track_buffer: 30
match_thresh: 0.8
fuse_score: true
gmc_method: sparseOptFlow
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: true
model: {reid_model}
"""


def player_reid_weights_path(model_root: str | Path | None = None) -> Path:
    """Return the expected local ReID ONNX path under the model root."""
    return resolve_model_root(model_root) / PLAYER_REID_WEIGHTS_NAME


def resolve_tracker_config(model_root: str | Path | None = None) -> str:
    """Return a built-in tracker name or a local BoT-SORT yaml with ReID enabled."""
    reid_path = player_reid_weights_path(model_root)
    if reid_path.is_file():
        return _write_botsort_reid_config(reid_path.resolve())
    return BYTE_TRACK_TRACKER


def track_players(
    frames: FrameSource | Iterable[np.ndarray],
    detector: BasketballDetector,
    *,
    model_root: str | Path | None = None,
) -> list[list[TrackedPerson]]:
    """Track players across BGR frames using ByteTrack or local ReID BoT-SORT."""
    tracker = resolve_tracker_config(model_root)
    model = detector.player_model
    tracked_frames: list[list[TrackedPerson]] = []
    frame_iter = open_frame_source(frames)
    try:
        for index, frame in enumerate(frame_iter):
            tracked_frames.append(
                track_players_on_frame(
                    model,
                    frame,
                    persist=index > 0,
                    tracker=tracker,
                )
            )
    finally:
        close_frame_iterator(frame_iter)
    return tracked_frames


def track_players_on_frame(
    model: object,
    frame: np.ndarray,
    *,
    persist: bool,
    tracker: str,
) -> list[TrackedPerson]:
    """Track players on one BGR frame and merge stacked partial-body boxes."""
    results = model.track(
        frame,
        persist=persist,
        tracker=tracker,
        verbose=False,
    )
    return _merge_tracked_people(_tracked_people_from_results(model, results))


def _write_botsort_reid_config(reid_path: Path) -> str:
    """Write a BoT-SORT yaml that points ReID at a local ONNX file only."""
    content = _BOTSORT_DEFAULTS.format(reid_model=reid_path.as_posix())
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        prefix="hoop-botsort-",
        delete=False,
        encoding="utf-8",
    )
    with handle:
        handle.write(content)
    return handle.name


def _tracked_people_from_results(model: object, results: object) -> list[TrackedPerson]:
    if not results:
        return []
    result = results[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    xyxy = _as_numpy(getattr(boxes, "xyxy", None))
    conf = _as_numpy(getattr(boxes, "conf", None))
    class_ids = _as_numpy(getattr(boxes, "cls", None))
    track_ids = _as_numpy(getattr(boxes, "id", None))
    if xyxy.size == 0:
        return []
    rows = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(conf, dtype=np.float64).reshape(-1)
    ids = np.asarray(class_ids, dtype=np.int64).reshape(-1) if class_ids.size else np.zeros(0)
    names = getattr(model, "names", {})
    tracked: list[TrackedPerson] = []
    for index in range(rows.shape[0]):
        class_id = int(ids[index]) if index < ids.shape[0] else -1
        class_name = _class_name(names, class_id)
        if not _keep_class(model, class_name, PLAYER_CLASS_NAMES):
            continue
        track_id = _track_id_at_index(track_ids, index)
        if track_id is None:
            track_id = -(index + 1)
        score = float(scores[index]) if index < scores.shape[0] else None
        box = PersonBox(
            x1=float(rows[index, 0]),
            y1=float(rows[index, 1]),
            x2=float(rows[index, 2]),
            y2=float(rows[index, 3]),
            score=score,
        )
        tracked.append(TrackedPerson(track_id=track_id, box=box))
    return tracked


def _merge_tracked_people(people: list[TrackedPerson]) -> list[TrackedPerson]:
    """Union stacked partial-body tracks into one shooter while keeping a track id."""
    merged = list(people)
    changed = True
    while changed:
        changed = False
        next_people: list[TrackedPerson] = []
        used = [False] * len(merged)
        for index, person in enumerate(merged):
            if used[index]:
                continue
            current = person
            used[index] = True
            for other_index in range(index + 1, len(merged)):
                if used[other_index]:
                    continue
                other = merged[other_index]
                if _should_merge_players(current.box, other.box):
                    current = TrackedPerson(
                        track_id=_preferred_track_id(current, other),
                        box=_union_boxes(current.box, other.box),
                    )
                    used[other_index] = True
                    changed = True
            next_people.append(current)
        merged = next_people
    return merged


def _preferred_track_id(first: TrackedPerson, second: TrackedPerson) -> int:
    first_score = first.box.score if first.box.score is not None else 0.0
    second_score = second.box.score if second.box.score is not None else 0.0
    if second_score > first_score:
        return second.track_id
    return first.track_id


def _track_id_at_index(track_ids: np.ndarray, index: int) -> int | None:
    if track_ids.size == 0 or index >= track_ids.reshape(-1).shape[0]:
        return None
    value = float(track_ids.reshape(-1)[index])
    if not np.isfinite(value):
        return None
    return int(value)
