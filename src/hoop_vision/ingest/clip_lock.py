"""Detect, lock, and crop the shooter across a clip."""

from __future__ import annotations

import numpy as np

from hoop_vision.ingest.broadcast import lock_broadcast_shooter
from hoop_vision.ingest.crop import crop_shooter_boxes
from hoop_vision.ingest.detect import (
    BallBox,
    BasketballDetector,
    detect_frame,
    detect_people_frame,
    load_basketball_detector,
)
from hoop_vision.ingest.phone import PersonBox, lock_phone_shooter


def lock_and_crop_frames(
    frames: list[np.ndarray],
    source_type: str,
    frame_width: int,
    frame_height: int,
    *,
    click_xy: tuple[float, float] | None = None,
    detector: BasketballDetector | None = None,
) -> list[PersonBox]:
    """Detect, lock, and crop the shooter across a clip."""
    loaded = detector if detector is not None else load_basketball_detector()
    detections = []
    balls: list[BallBox | None] = []
    for frame in frames:
        if source_type == "broadcast":
            people, ball = detect_frame(loaded, frame)
            balls.append(ball)
        else:
            people = detect_people_frame(loaded, frame)
        detections.append(people)
    if source_type == "broadcast":
        locked = lock_broadcast_shooter(detections, balls, click_xy=click_xy).boxes
    else:
        locked = lock_phone_shooter(detections, click_xy=click_xy).boxes
    return crop_shooter_boxes(locked, frame_width, frame_height)
