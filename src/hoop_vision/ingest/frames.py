"""Open BGR frames from a video path, factory, or in-memory sequence."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

FrameSource = (
    Path | Sequence[np.ndarray] | Callable[[], Iterable[np.ndarray]] | Iterable[np.ndarray]
)


def open_frame_source(source: FrameSource) -> Iterator[np.ndarray]:
    """Yield BGR frames from a video path, frame factory, or in-memory frames."""
    if isinstance(source, Path):
        from hoop_vision.pose.extract import iter_video_frames

        frames, _fps = iter_video_frames(source)
        return frames
    if callable(source):
        return iter(source())
    return iter(source)


def close_frame_iterator(frames: Iterator[np.ndarray]) -> None:
    """Release a decode iterator when it owns an open capture."""
    closer = getattr(frames, "close", None)
    if callable(closer):
        closer()
