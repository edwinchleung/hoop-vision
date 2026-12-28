"""Parse and validate optional shooter-lock cues from API, sidecar, and manifest."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TEAM_SIDES = frozenset({"home", "away"})
_HEX_COLOR = re.compile(r"^#?[0-9a-fA-F]{6}$")


class LockCueError(ValueError):
    """Raised when lock cue fields are invalid."""


@dataclass(frozen=True, slots=True)
class LockCues:
    """Optional click, jersey, and team-color hints for shooter lock."""

    click_xy: tuple[float, float] | None = None
    click_frame: int = 0
    jersey_number: int | None = None
    team_color: str | None = None


def parse_jersey_number(value: object | None) -> int | None:
    """Return an int in 0–99, or None when value is absent."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise LockCueError("jersey_number must be an integer between 0 and 99")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and value.is_integer():
        number = int(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            number = int(text)
        except ValueError as exc:
            raise LockCueError("jersey_number must be an integer between 0 and 99") from exc
    if not 0 <= number <= 99:
        raise LockCueError("jersey_number must be between 0 and 99")
    return number


def parse_click_frame(value: object | None, *, default: int = 0) -> int:
    """Return a non-negative frame index for click placement."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise LockCueError("click_frame must be a non-negative integer")
    if isinstance(value, int):
        frame = value
    elif isinstance(value, float) and value.is_integer():
        frame = int(value)
    else:
        text = str(value).strip()
        if not text:
            return default
        try:
            frame = int(text)
        except ValueError as exc:
            raise LockCueError("click_frame must be a non-negative integer") from exc
    if frame < 0:
        raise LockCueError("click_frame must be a non-negative integer")
    return frame


def parse_click_xy(
    click_x: object | None,
    click_y: object | None,
) -> tuple[float, float] | None:
    """Return click coordinates when both axes are present."""
    if click_x is None and click_y is None:
        return None
    if click_x is None or click_y is None:
        raise LockCueError("click_x and click_y must be provided together")
    try:
        return (float(click_x), float(click_y))
    except (TypeError, ValueError) as exc:
        raise LockCueError("click_x and click_y must be numbers") from exc


def parse_team_color(value: object | None) -> str | None:
    """Return home/away, a hex color, or a short team name hint."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    lowered = text.lower()
    if lowered in _TEAM_SIDES:
        return lowered
    if _HEX_COLOR.fullmatch(text):
        return text if text.startswith("#") else f"#{text}"
    if len(text) > 64:
        raise LockCueError("team_color hint is too long")
    return text


def lock_cues_from_mapping(payload: dict[str, object]) -> LockCues:
    """Build LockCues from optional keys on a sidecar or manifest entry."""
    click_xy = parse_click_xy(payload.get("click_x"), payload.get("click_y"))
    return LockCues(
        click_xy=click_xy,
        click_frame=parse_click_frame(payload.get("click_frame")),
        jersey_number=parse_jersey_number(payload.get("jersey_number")),
        team_color=parse_team_color(payload.get("team_color")),
    )


def optional_lock_cues_from_mapping(payload: dict[str, object]) -> LockCues:
    """Parse optional lock cues, rejecting invalid values with LockCueError."""
    keys = ("click_x", "click_y", "click_frame", "jersey_number", "team_color")
    if not any(key in payload for key in keys):
        return LockCues()
    return lock_cues_from_mapping(payload)
