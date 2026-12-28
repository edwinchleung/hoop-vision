"""Ultralytics BoT-SORT / ByteTrack wrapper for basketball player detections."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from hoop_vision.ingest.broadcast import TrackedPerson
from hoop_vision.ingest.detect import (
    PLAYER_CLASS_NAMES,
    BasketballDetector,
    _as_numpy,
    _class_name,
    _keep_class,
    resolve_model_root,
)
from hoop_vision.ingest.phone import PersonBox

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
    frames: Sequence[np.ndarray],
    detector: BasketballDetector,
    *,
    model_root: str | Path | None = None,
) -> list[list[TrackedPerson]]:
    """Track players across BGR frames using ByteTrack or local ReID BoT-SORT."""
    tracker = resolve_tracker_config(model_root)
    model = detector.player_model
    tracked_frames: list[list[TrackedPerson]] = []
    for frame in frames:
        results = model.track(frame, persist=True, tracker=tracker, verbose=False)
        tracked_frames.append(_tracked_people_from_results(model, results))
    return tracked_frames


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
            continue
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


def _track_id_at_index(track_ids: np.ndarray, index: int) -> int | None:
    if track_ids.size == 0 or index >= track_ids.reshape(-1).shape[0]:
        return None
    value = float(track_ids.reshape(-1)[index])
    if not np.isfinite(value):
        return None
    return int(value)
