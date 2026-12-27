"""Basketball-tuned player and ball detector loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.ingest.phone import PersonBox

PLAYERS_WEIGHTS_NAME = "basketball-players.pt"
BALL_WEIGHTS_NAME = "basketball-ball.pt"
DEFAULT_MODEL_ROOT = Path("data/models")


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


def detect_frame(
    detector: BasketballDetector,
    frame_bgr: np.ndarray,
) -> tuple[list[PersonBox], BallBox | None]:
    """Detect people and the ball on one BGR frame using already loaded local models."""
    people = [
        PersonBox(
            x1=float(row[0]), y1=float(row[1]), x2=float(row[2]), y2=float(row[3]), score=score
        )
        for row, score in _predict_boxes(detector.player_model, frame_bgr)
    ]
    balls = [
        BallBox(x1=float(row[0]), y1=float(row[1]), x2=float(row[2]), y2=float(row[3]), score=score)
        for row, score in _predict_boxes(detector.ball_model, frame_bgr)
    ]
    ball = max(balls, key=lambda item: item.score or 0.0) if balls else None
    return people, ball


def _require_weights(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing basketball detector weights: {path}")


def _load_yolo(weights: Path) -> object:
    from ultralytics import YOLO

    return YOLO(str(weights.resolve()))


def _predict_boxes(model: object, frame_bgr: np.ndarray) -> list[tuple[np.ndarray, float]]:
    results = model(frame_bgr, verbose=False)
    if not results:
        return []
    boxes = getattr(results[0], "boxes", None)
    if boxes is None:
        return []
    xyxy = _as_numpy(getattr(boxes, "xyxy", None))
    conf = _as_numpy(getattr(boxes, "conf", None))
    if xyxy.size == 0:
        return []
    rows = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(conf, dtype=np.float64).reshape(-1)
    return [(rows[index], float(scores[index])) for index in range(rows.shape[0])]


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
