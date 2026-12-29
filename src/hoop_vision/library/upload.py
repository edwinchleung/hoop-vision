"""Write uploaded library clips into the inbox and ingest them."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hoop_vision.data.paths import resolve_inbox_root
from hoop_vision.data.schema import require_path_id
from hoop_vision.ingest.cues import LockCues, optional_lock_cues_from_mapping
from hoop_vision.library.ingest import InboxProcessClip, IngestReport, ingest_inbox
from hoop_vision.library.sidecar import InboxSidecar, parse_inbox_sidecar

_UNSAFE_STEM_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_SidecarPayload = dict[str, str | int | float]


class LibraryUploadError(ValueError):
    """Raised when a library upload cannot be written or validated."""


@dataclass(frozen=True, slots=True)
class LibraryUploadClip:
    """One uploaded video with optional per-clip lock cues."""

    filename: str
    video_bytes: bytes
    click_x: float | None = None
    click_y: float | None = None
    click_frame: int = 0
    jersey_number: int | None = None
    team_color: str | None = None


@dataclass(frozen=True, slots=True)
class LibraryUploadRequest:
    """Shared player metadata for a batch of uploaded clips."""

    player_id: str
    player_name: str
    source_type: str
    shooting_side: str
    license: str
    source_url: str = ""
    provenance: str = ""
    clips: tuple[LibraryUploadClip, ...] = ()


def pair_library_upload_clips(
    videos: Sequence[tuple[str, bytes]],
    clip_cues: Sequence[Mapping[str, object]],
) -> tuple[LibraryUploadClip, ...]:
    """Pair each (filename, video_bytes) with its cue mapping in the same order."""
    if len(videos) != len(clip_cues):
        raise LibraryUploadError(
            f"clips length {len(clip_cues)} does not match {len(videos)} uploaded files"
        )
    clips: list[LibraryUploadClip] = []
    for (filename, video_bytes), raw_cues in zip(videos, clip_cues, strict=True):
        if not isinstance(raw_cues, Mapping):
            raise LibraryUploadError("each clips entry must be an object")
        try:
            cues = optional_lock_cues_from_mapping(dict(raw_cues))
        except ValueError as exc:
            raise LibraryUploadError(str(exc)) from exc
        click_x, click_y = cues.click_xy if cues.click_xy is not None else (None, None)
        clips.append(
            LibraryUploadClip(
                filename=filename,
                video_bytes=video_bytes,
                click_x=click_x,
                click_y=click_y,
                click_frame=cues.click_frame,
                jersey_number=cues.jersey_number,
                team_color=cues.team_color,
            )
        )
    return tuple(clips)


def validate_library_upload(request: LibraryUploadRequest) -> None:
    """Raise LibraryUploadError when the request could not be written to the inbox."""
    _plan_inbox_clips(request, None)


def write_library_inbox_clips(
    request: LibraryUploadRequest,
    *,
    inbox_root: Path | None = None,
) -> tuple[Path, ...]:
    """Validate the request, write mp4+sidecar pairs, and return written video paths."""
    planned = _plan_inbox_clips(request, inbox_root)
    planned[0][0].parent.mkdir(parents=True, exist_ok=True)
    for video_path, video_bytes, payload in planned:
        video_path.write_bytes(video_bytes)
        video_path.with_suffix(".json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return tuple(video_path for video_path, _, _ in planned)


def _plan_inbox_clips(
    request: LibraryUploadRequest,
    inbox_root: Path | None,
) -> list[tuple[Path, bytes, _SidecarPayload]]:
    if not request.clips:
        raise LibraryUploadError("library upload requires at least one clip")
    inbox = Path(inbox_root) if inbox_root is not None else resolve_inbox_root()
    try:
        player_id = require_path_id(request.player_id, "player_id")
        player_dir = inbox / player_id
        planned: list[tuple[Path, bytes, _SidecarPayload]] = []
        taken = _taken_stems(player_dir)
        for clip in request.clips:
            if not clip.video_bytes:
                raise LibraryUploadError(f"clip {clip.filename!r} is empty")
            stem = _free_stem(_clip_stem(clip.filename), taken)
            require_path_id(f"{player_id}-{stem}", "shot_id")
            taken.add(stem.casefold())
            planned.append(
                (player_dir / f"{stem}.mp4", clip.video_bytes, _sidecar_payload(request, clip))
            )
    except LibraryUploadError:
        raise
    except ValueError as exc:
        raise LibraryUploadError(str(exc)) from exc
    return planned


def ingest_library_upload(
    request: LibraryUploadRequest,
    *,
    inbox_root: Path | None = None,
    library_root: Path | None = None,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
    report_root: Path | None = None,
    process_clip: InboxProcessClip | None = None,
) -> IngestReport:
    """Write inbox clips then run ingest_inbox with the same path overrides."""
    write_library_inbox_clips(request, inbox_root=inbox_root)
    return ingest_inbox(
        inbox_root=inbox_root,
        library_root=library_root,
        processed_root=processed_root,
        catalog_path=catalog_path,
        report_root=report_root,
        process_clip=process_clip,
    )


def _clip_stem(filename: str) -> str:
    name = Path(Path(filename).name)
    if name.suffix.lower() != ".mp4":
        raise LibraryUploadError(f"clip {filename!r} must be an .mp4 file")
    stem = _UNSAFE_STEM_CHARS.sub("-", name.stem).strip("-.")
    if not stem:
        raise LibraryUploadError(f"clip {filename!r} has an empty stem")
    return stem


def _taken_stems(player_dir: Path) -> set[str]:
    if not player_dir.is_dir():
        return set()
    return {
        child.stem.casefold()
        for child in player_dir.iterdir()
        if child.suffix.lower() in {".mp4", ".json"}
    }


def _free_stem(stem: str, taken: set[str]) -> str:
    candidate = stem
    suffix = 1
    while candidate.casefold() in taken:
        suffix += 1
        candidate = f"{stem}-{suffix}"
    return candidate


def _sidecar_payload(request: LibraryUploadRequest, clip: LibraryUploadClip) -> _SidecarPayload:
    sidecar = parse_inbox_sidecar(
        {
            "player_id": request.player_id,
            "player_name": request.player_name,
            "source_type": request.source_type,
            "shooting_side": request.shooting_side,
            "license": request.license,
            "source_url": request.source_url,
            "provenance": request.provenance,
            "click_x": clip.click_x,
            "click_y": clip.click_y,
            "click_frame": clip.click_frame,
            "jersey_number": clip.jersey_number,
            "team_color": clip.team_color,
        },
        folder_player_id=request.player_id,
    )
    return _payload_from_sidecar(sidecar)


def _payload_from_sidecar(sidecar: InboxSidecar) -> _SidecarPayload:
    payload: _SidecarPayload = {
        "player_id": sidecar.player_id,
        "player_name": sidecar.player_name,
        "source_type": sidecar.source_type,
        "shooting_side": sidecar.shooting_side,
        "license": sidecar.license,
    }
    if sidecar.source_url:
        payload["source_url"] = sidecar.source_url
    if sidecar.provenance:
        payload["provenance"] = sidecar.provenance
    payload.update(_cue_payload(sidecar.lock_cues))
    return payload


def _cue_payload(cues: LockCues) -> _SidecarPayload:
    payload: _SidecarPayload = {}
    if cues.click_xy is not None:
        payload["click_x"], payload["click_y"] = cues.click_xy
    if cues.click_frame:
        payload["click_frame"] = cues.click_frame
    if cues.jersey_number is not None:
        payload["jersey_number"] = cues.jersey_number
    if cues.team_color is not None:
        payload["team_color"] = cues.team_color
    return payload
