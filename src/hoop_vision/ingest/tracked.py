"""Shared tracker output types."""

from __future__ import annotations

from dataclasses import dataclass

from hoop_vision.ingest.phone import PersonBox


@dataclass(frozen=True, slots=True)
class TrackedPerson:
    """One person box with a stable tracker id."""

    track_id: int
    box: PersonBox
