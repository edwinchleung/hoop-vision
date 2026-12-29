"""Library propose-clips request handling and fixture or live proposal runs."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from hoop_vision.library.propose import propose_shot_ranges
from hoop_vision.library.split import require_source_duration
from hoop_vision.pose.extract import read_video_frames


@dataclass(frozen=True, slots=True)
class LibraryProposeRequest:
    """Validated highlight source plus shooter click for attempt proposal."""

    video_bytes: bytes
    filename: str
    source_type: str
    shooting_side: str
    click_xy: tuple[float, float]
    click_frame: int
    jersey_number: int | None = None
    team_color: str | None = None


def inspect_propose_video(video_bytes: bytes, filename: str, click_frame: int) -> tuple[int, float]:
    """Decode a propose upload and reject unreadable, empty, long, or out-of-range clicks."""
    if not video_bytes:
        raise ValueError("upload is empty")
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(video_bytes)
        temp_path = Path(handle.name)
    try:
        frames, fps = read_video_frames(temp_path)
        require_source_duration(len(frames), fps)
        if click_frame >= len(frames):
            raise ValueError(
                f"click_frame {click_frame} is out of range (clip has {len(frames)} frames)"
            )
        return len(frames), float(fps)
    except FileNotFoundError as exc:
        raise ValueError("video is unreadable") from exc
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
            jersey_number=request.jersey_number,
            team_color=request.team_color,
        )
    finally:
        temp_path.unlink(missing_ok=True)
