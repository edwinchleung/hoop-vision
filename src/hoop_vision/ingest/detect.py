"""Basketball-tuned player and ball detector loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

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


def _require_weights(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing basketball detector weights: {path}")


def _load_yolo(weights: Path) -> object:
    from ultralytics import YOLO

    return YOLO(str(weights.resolve()))
