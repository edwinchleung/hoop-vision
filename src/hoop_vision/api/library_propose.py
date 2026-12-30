"""Library propose-clips request handling and fixture or live proposal runs."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from hoop_vision.library.propose import propose_shot_ranges, scan_scene_ranges
from hoop_vision.library.split import MAX_SOURCE_SECONDS
from hoop_vision.pose.extract import inspect_video_timing, probe_video


@dataclass(frozen=True, slots=True)
class LibraryProposeRequest:
    """Validated highlight source plus shooter click for attempt proposal."""

    video_bytes: bytes
    filename: str
    source_type: str
    shooting_side: str
    click_xy: tuple[float, float]
    click_frame: int
    scene_start: int
    scene_end: int
    jersey_number: int | None = None
    team_color: str | None = None


def inspect_library_timing(video_bytes: bytes, filename: str) -> tuple[int, float]:
    """Read Library timing and reject unreadable, empty, or over-long clips."""
    if not video_bytes:
        raise ValueError("upload is empty")
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(video_bytes)
        temp_path = Path(handle.name)
    try:
        frame_count, fps = inspect_video_timing(temp_path, max_seconds=MAX_SOURCE_SECONDS)
        return frame_count, float(fps)
    except FileNotFoundError as exc:
        raise ValueError("video is unreadable") from exc
    finally:
        temp_path.unlink(missing_ok=True)


def inspect_propose_video(
    video_bytes: bytes,
    filename: str,
    click_frame: int,
    scene_start: int,
    scene_end: int,
) -> tuple[int, float]:
    """Decode a propose upload and reject unreadable, empty, long, or invalid scene clicks."""
    frame_count, fps = inspect_library_timing(video_bytes, filename)
    if click_frame >= frame_count or scene_end >= frame_count:
        suffix = Path(filename).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(video_bytes)
            temp_path = Path(handle.name)
        try:
            try:
                frame_count, fps = probe_video(temp_path, max_seconds=MAX_SOURCE_SECONDS)
            except FileNotFoundError as exc:
                raise ValueError("video is unreadable") from exc
        finally:
            temp_path.unlink(missing_ok=True)
    if click_frame >= frame_count:
        raise ValueError(
            f"click_frame {click_frame} is out of range (clip has {frame_count} frames)"
        )
    if scene_start < 0 or scene_end >= frame_count or scene_start > scene_end:
        raise ValueError("scene bounds are empty or out of range")
    if click_frame < scene_start or click_frame > scene_end:
        raise ValueError("click_frame is outside the cut range")
    return frame_count, fps


def run_library_scene_cuts(video_bytes: bytes, filename: str) -> dict[str, object]:
    """Write the source to a temp file and return camera-cut scene spans."""
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(video_bytes)
        temp_path = Path(handle.name)
    try:
        return scan_scene_ranges(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)


def run_library_propose(request: LibraryProposeRequest) -> dict[str, object]:
    """Write the source to a temp file and return proposed attempt ranges."""
    suffix = Path(request.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(request.video_bytes)
        temp_path = Path(handle.name)
    try:
        return propose_shot_ranges(
            temp_path,
            source_type=request.source_type,
            shooting_side=request.shooting_side,
            click_xy=request.click_xy,
            click_frame=request.click_frame,
            scene_start=request.scene_start,
            scene_end=request.scene_end,
            jersey_number=request.jersey_number,
            team_color=request.team_color,
        )
    finally:
        temp_path.unlink(missing_ok=True)
