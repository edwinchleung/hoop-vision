"""Scan a local inbox for jumpshot clips and sidecar JSON files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class InboxClip:
    """One inbox clip candidate under {player_id}/{clip_stem}."""

    player_id: str
    clip_stem: str
    video_path: Path | None
    sidecar_path: Path | None


def scan_inbox(inbox_root: Path) -> list[InboxClip]:
    """Return player-folder clip pairs. A missing inbox root is an empty scan."""
    root = Path(inbox_root)
    if not root.is_dir():
        return []
    clips: list[InboxClip] = []
    for player_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        videos: dict[str, Path] = {}
        sidecars: dict[str, Path] = {}
        for child in player_dir.iterdir():
            if not child.is_file():
                continue
            suffix = child.suffix.lower()
            if suffix == ".mp4":
                videos[child.stem] = child
            elif suffix == ".json":
                sidecars[child.stem] = child
        for stem in sorted(set(videos) | set(sidecars)):
            clips.append(
                InboxClip(
                    player_id=player_dir.name,
                    clip_stem=stem,
                    video_path=videos.get(stem),
                    sidecar_path=sidecars.get(stem),
                )
            )
    return clips
