"""Basketball-tuned player and ball detector loading."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.ingest.phone import PersonBox
from hoop_vision.versioning import file_sha256

PLAYERS_WEIGHTS_NAME = "basketball-players.pt"
BALL_WEIGHTS_NAME = "basketball-ball.pt"
DEFAULT_MODEL_ROOT = Path("data/models")
PLAYER_CLASS_NAMES = frozenset({"player", "person"})
BALL_CLASS_NAMES = frozenset({"ball", "basketball"})
PLAYER_MERGE_OVERLAP = 0.3
PLAYER_STACK_X_OVERLAP = 0.3
PLAYER_STACK_Y_GAP = 0.15


@dataclass(frozen=True, slots=True)
class BallBox:
    """Axis-aligned ball detection in xyxy coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float | None = None

    def center(self) -> tuple[float, float]:
        """Return the ball box center."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_xyxy(self) -> list[float]:
        """Return [x1, y1, x2, y2]."""
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass(slots=True)
class BasketballDetector:
    """Loaded basketball-tuned player and ball models."""

    player_weights: Path
    ball_weights: Path
    player_model: object
    ball_model: object


def resolve_model_root(model_root: str | Path | None = None) -> Path:
    """Return the detector weight directory from the argument, env, or default."""
    if model_root is not None:
        return Path(model_root)
    env_root = os.environ.get("HOOP_MODEL_ROOT")
    if env_root:
        return Path(env_root)
    return DEFAULT_MODEL_ROOT


def detector_weights_hash(model_root: str | Path | None = None) -> str:
    """Return a SHA-256 stamp covering player and ball detector weights."""
    root = resolve_model_root(model_root)
    digest = hashlib.sha256()
    digest.update(file_sha256(root / PLAYERS_WEIGHTS_NAME).encode("ascii"))
    digest.update(file_sha256(root / BALL_WEIGHTS_NAME).encode("ascii"))
    return digest.hexdigest()


def model_weight_hashes(model_root: str | Path | None = None) -> dict[str, str]:
    """Return detector and pose weight hashes for provenance stamps."""
    from hoop_vision.pose.extract import pose_weights_path

    return {
        "detector": detector_weights_hash(model_root),
        "pose": file_sha256(pose_weights_path()),
    }


def load_basketball_detector(model_root: str | Path | None = None) -> BasketballDetector:
    """Load basketball-tuned player and ball weights from the local model root."""
    root = resolve_model_root(model_root)
    player_weights = root / PLAYERS_WEIGHTS_NAME
    ball_weights = root / BALL_WEIGHTS_NAME
    _require_weights(player_weights)
    _require_weights(ball_weights)
    return BasketballDetector(
        player_weights=player_weights,
        ball_weights=ball_weights,
        player_model=_load_yolo(player_weights),
        ball_model=_load_yolo(ball_weights),
    )


def detect_people_frame(detector: BasketballDetector, frame_bgr: np.ndarray) -> list[PersonBox]:
    """Detect people on one BGR frame without running the ball model."""
    people = [
        PersonBox(
            x1=float(row[0]), y1=float(row[1]), x2=float(row[2]), y2=float(row[3]), score=score
        )
        for row, score, class_name in _predict_boxes(detector.player_model, frame_bgr)
        if _keep_class(detector.player_model, class_name, PLAYER_CLASS_NAMES)
    ]
    return _merge_player_boxes(people)


def detect_ball_frame(detector: BasketballDetector, frame_bgr: np.ndarray) -> BallBox | None:
    """Detect the highest-confidence ball on one BGR frame."""
    balls = [
        BallBox(x1=float(row[0]), y1=float(row[1]), x2=float(row[2]), y2=float(row[3]), score=score)
        for row, score, class_name in _predict_boxes(detector.ball_model, frame_bgr)
        if _keep_class(detector.ball_model, class_name, BALL_CLASS_NAMES)
    ]
    if not balls:
        return None
    return max(balls, key=lambda item: item.score or 0.0)


def detect_frame(
    detector: BasketballDetector,
    frame_bgr: np.ndarray,
) -> tuple[list[PersonBox], BallBox | None]:
    """Detect people and the ball on one BGR frame using already loaded local models."""
    return detect_people_frame(detector, frame_bgr), detect_ball_frame(detector, frame_bgr)


def _require_weights(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing basketball detector weights: {path}")


def _load_yolo(weights: Path) -> object:
    from ultralytics import YOLO

    return YOLO(str(weights.resolve()))


def _predict_boxes(model: object, frame_bgr: np.ndarray) -> list[tuple[np.ndarray, float, str]]:
    results = model(frame_bgr, verbose=False)
    if not results:
        return []
    boxes = getattr(results[0], "boxes", None)
    if boxes is None:
        return []
    xyxy = _as_numpy(getattr(boxes, "xyxy", None))
    conf = _as_numpy(getattr(boxes, "conf", None))
    class_ids = _as_numpy(getattr(boxes, "cls", None))
    if xyxy.size == 0:
        return []
    rows = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(conf, dtype=np.float64).reshape(-1)
    ids = np.asarray(class_ids, dtype=np.int64).reshape(-1) if class_ids.size else np.zeros(0)
    names = getattr(model, "names", {})
    predicted: list[tuple[np.ndarray, float, str]] = []
    for index in range(rows.shape[0]):
        class_id = int(ids[index]) if index < ids.shape[0] else -1
        predicted.append((rows[index], float(scores[index]), _class_name(names, class_id)))
    return predicted


def _merge_player_boxes(people: list[PersonBox]) -> list[PersonBox]:
    """Union overlapping or stacked partial-body player boxes into one shooter box."""
    merged = list(people)
    changed = True
    while changed:
        changed = False
        next_boxes: list[PersonBox] = []
        used = [False] * len(merged)
        for index, box in enumerate(merged):
            if used[index]:
                continue
            current = box
            used[index] = True
            for other_index in range(index + 1, len(merged)):
                if used[other_index]:
                    continue
                other = merged[other_index]
                if _should_merge_players(current, other):
                    current = _union_boxes(current, other)
                    used[other_index] = True
                    changed = True
            next_boxes.append(current)
        merged = next_boxes
    return merged


def _should_merge_players(first: PersonBox, second: PersonBox) -> bool:
    inter = _intersection_area(first, second)
    smaller = min(first.area(), second.area())
    if smaller > 0.0 and inter / smaller >= PLAYER_MERGE_OVERLAP:
        return True
    x_overlap = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    min_width = min(max(0.0, first.x2 - first.x1), max(0.0, second.x2 - second.x1))
    if min_width <= 0.0 or x_overlap / min_width < PLAYER_STACK_X_OVERLAP:
        return False
    gap = max(0.0, max(first.y1, second.y1) - min(first.y2, second.y2))
    max_height = max(first.y2 - first.y1, second.y2 - second.y1)
    return max_height > 0.0 and gap / max_height <= PLAYER_STACK_Y_GAP


def _union_boxes(first: PersonBox, second: PersonBox) -> PersonBox:
    scores = [score for score in (first.score, second.score) if score is not None]
    return PersonBox(
        x1=min(first.x1, second.x1),
        y1=min(first.y1, second.y1),
        x2=max(first.x2, second.x2),
        y2=max(first.y2, second.y2),
        score=max(scores) if scores else None,
    )


def _intersection_area(first: PersonBox, second: PersonBox) -> float:
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _keep_class(model: object, class_name: str, allowed: frozenset[str]) -> bool:
    """Keep a box when its class matches, or when the model has no matching class names."""
    names = getattr(model, "names", {})
    model_names = {
        str(name).strip().lower() for name in (names.values() if isinstance(names, dict) else names)
    }
    if not (model_names & allowed):
        return True
    return class_name.strip().lower() in allowed


def _class_name(names: object, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), "")))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return ""


def _as_numpy(value: object) -> np.ndarray:
    if value is None:
        return np.zeros((0,), dtype=np.float64)
    array = value
    if hasattr(array, "detach"):
        array = array.detach()
    if hasattr(array, "cpu"):
        array = array.cpu()
    if hasattr(array, "numpy"):
        array = array.numpy()
    return np.asarray(array, dtype=np.float64)
