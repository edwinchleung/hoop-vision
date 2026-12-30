"""Write uploaded library clips into the inbox and ingest them."""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from hoop_vision.data.paths import resolve_inbox_root, resolve_library_root
from hoop_vision.data.schema import require_path_id
from hoop_vision.ingest.cues import LockCues, optional_lock_cues_from_mapping
from hoop_vision.library.ingest import (
    InboxProcessClip,
    IngestReport,
    clip_content_hash,
    ingest_inbox,
)
from hoop_vision.library.ledger import LEDGER_NAME, IngestLedger
from hoop_vision.library.player_id import load_library_players, resolve_player_id
from hoop_vision.library.sidecar import InboxSidecar, parse_inbox_sidecar
from hoop_vision.library.split import (
    MAX_SOURCE_SECONDS,
    remap_click_frame,
    write_video_frame_range,
)
from hoop_vision.pose.extract import inspect_video_timing, probe_video
from hoop_vision.versioning import PIPELINE_VERSION

_UNSAFE_STEM_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_RETRYABLE_STATUSES = frozenset({"failed", "rejected"})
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
class LibraryRangeSource:
    """One highlight plus inclusive ranges to cut after the ingest slot is taken."""

    filename: str
    video_bytes: bytes
    ranges: tuple[Mapping[str, object], ...]


@dataclass(frozen=True, slots=True)
class LibraryUploadRequest:
    """Shared player metadata for a batch of uploaded clips."""

    player_name: str
    source_type: str
    shooting_side: str
    player_id: str = ""
    source_url: str = ""
    provenance: str = ""
    clips: tuple[LibraryUploadClip, ...] = ()
    range_source: LibraryRangeSource | None = None


@dataclass(frozen=True, slots=True)
class LibraryUploadResult:
    """Ingest report plus the inbox video paths written for this upload, in clip order."""

    report: IngestReport
    video_paths: tuple[Path, ...]


def clips_from_source_ranges(
    filename: str,
    video_bytes: bytes,
    ranges: Sequence[Mapping[str, object]],
) -> tuple[LibraryUploadClip, ...]:
    """Cut one source video into inbox clips for each inclusive range."""
    if not video_bytes:
        raise LibraryUploadError("library upload requires at least one clip")
    if not ranges:
        raise LibraryUploadError("ranges must contain at least one clip")
    stem = _clip_stem(filename)
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.TemporaryDirectory() as tmp:
        source_path = Path(tmp) / f"source{suffix}"
        source_path.write_bytes(video_bytes)
        try:
            frame_count, fps = inspect_video_timing(source_path, max_seconds=MAX_SOURCE_SECONDS)
            parsed_ranges = [parse_range_fields(raw_range) for raw_range in ranges]
            if any(end_frame >= frame_count for _start, end_frame, _cues in parsed_ranges):
                frame_count, fps = probe_video(source_path, max_seconds=MAX_SOURCE_SECONDS)
        except (FileNotFoundError, ValueError) as exc:
            raise LibraryUploadError(str(exc) if str(exc) else "video is unreadable") from exc
        clips: list[LibraryUploadClip] = []
        for index, (start_frame, end_frame, cues) in enumerate(parsed_ranges, start=1):
            if end_frame >= frame_count:
                raise LibraryUploadError("range is empty or out of range")
            dest_path = Path(tmp) / f"{stem}-{index}.mp4"
            try:
                write_video_frame_range(
                    source_path, fps, frame_count, start_frame, end_frame, dest_path
                )
            except ValueError as exc:
                raise LibraryUploadError(str(exc)) from exc
            click_x, click_y = cues.click_xy if cues.click_xy is not None else (None, None)
            click_frame = cues.click_frame
            if cues.click_xy is not None:
                try:
                    click_frame = remap_click_frame(cues.click_frame, start_frame, end_frame)
                except ValueError as exc:
                    raise LibraryUploadError(str(exc)) from exc
            clips.append(
                LibraryUploadClip(
                    filename=f"{stem}-{index}.mp4",
                    video_bytes=dest_path.read_bytes(),
                    click_x=click_x,
                    click_y=click_y,
                    click_frame=click_frame,
                    jersey_number=cues.jersey_number,
                    team_color=cues.team_color,
                )
            )
    return tuple(clips)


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
    _plan_inbox_clips(request, None, None, None)


def validate_library_upload_metadata(request: LibraryUploadRequest) -> None:
    """Raise LibraryUploadError when player fields cannot form a sidecar."""
    try:
        resolved = _with_resolved_player_id(request, None)
        parse_inbox_sidecar(
            {
                "player_id": resolved.player_id,
                "player_name": resolved.player_name,
                "source_type": resolved.source_type,
                "shooting_side": resolved.shooting_side,
                "source_url": resolved.source_url,
                "provenance": resolved.provenance,
            },
            folder_player_id=resolved.player_id,
        )
    except LibraryUploadError:
        raise
    except ValueError as exc:
        raise LibraryUploadError(str(exc)) from exc


def write_library_inbox_clips(
    request: LibraryUploadRequest,
    *,
    inbox_root: Path | None = None,
    library_root: Path | None = None,
) -> tuple[Path, ...]:
    """Validate the request, write mp4+sidecar pairs, and return written video paths.

    With library_root, a retry of the same video replaces its failed or rejected inbox pair.
    """
    ledger = None if library_root is None else IngestLedger.load(Path(library_root) / LEDGER_NAME)
    planned = _plan_inbox_clips(request, inbox_root, ledger, library_root)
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
    ledger: IngestLedger | None,
    library_root: Path | None,
) -> list[tuple[Path, bytes, _SidecarPayload]]:
    if not request.clips:
        raise LibraryUploadError("library upload requires at least one clip")
    inbox = Path(inbox_root) if inbox_root is not None else resolve_inbox_root()
    try:
        request = _with_resolved_player_id(request, library_root)
        player_id = request.player_id
        player_dir = inbox / player_id
        planned: list[tuple[Path, bytes, _SidecarPayload]] = []
        taken = _taken_stems(player_dir)
        retryable = _retryable_videos(player_dir, ledger) if ledger is not None else {}
        for clip in request.clips:
            if not clip.video_bytes:
                raise LibraryUploadError(f"clip {clip.filename!r} is empty")
            stem = _free_stem(_clip_stem(clip.filename), clip.video_bytes, taken, retryable)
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
    uploaded_only: bool = False,
) -> LibraryUploadResult:
    """Write inbox clips then run ingest_inbox with the same path overrides."""
    if request.range_source is not None:
        source = request.range_source
        request = replace(
            request,
            clips=clips_from_source_ranges(source.filename, source.video_bytes, source.ranges),
            range_source=None,
        )
    library = Path(library_root) if library_root is not None else resolve_library_root()
    video_paths = write_library_inbox_clips(request, inbox_root=inbox_root, library_root=library)
    report = ingest_inbox(
        inbox_root=inbox_root,
        library_root=library_root,
        processed_root=processed_root,
        catalog_path=catalog_path,
        report_root=report_root,
        process_clip=process_clip,
        only_videos=video_paths if uploaded_only else None,
    )
    return LibraryUploadResult(report=report, video_paths=video_paths)


def parse_range_fields(raw_range: Mapping[str, object]) -> tuple[int, int, LockCues]:
    """Return start, end, and lock cues from one ranges entry without decoding."""
    if not isinstance(raw_range, Mapping):
        raise LibraryUploadError("each ranges entry must be an object")
    try:
        start_frame = _require_frame_index(raw_range.get("start_frame"), "start_frame")
        end_frame = _require_frame_index(raw_range.get("end_frame"), "end_frame")
        cues = optional_lock_cues_from_mapping(dict(raw_range))
    except (TypeError, ValueError) as exc:
        raise LibraryUploadError(str(exc)) from exc
    if start_frame > end_frame:
        raise LibraryUploadError("range is empty or out of range")
    return start_frame, end_frame, cues


def _require_frame_index(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LibraryUploadError(f"{field} must be an integer")
    if value < 0:
        raise LibraryUploadError(f"{field} must be a non-negative integer")
    return value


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


def _retryable_videos(player_dir: Path, ledger: IngestLedger) -> dict[str, Path]:
    if not player_dir.is_dir():
        return {}
    files = {child.name: child for child in player_dir.iterdir() if child.is_file()}
    retryable: dict[str, Path] = {}
    for video_path in files.values():
        sidecar_path = files.get(f"{video_path.stem}.json")
        if video_path.suffix != ".mp4" or sidecar_path is None:
            continue
        entry = ledger.lookup(clip_content_hash(video_path, sidecar_path), PIPELINE_VERSION)
        if entry is not None and entry.status in _RETRYABLE_STATUSES:
            retryable[video_path.stem.casefold()] = video_path
    return retryable


def _free_stem(
    stem: str,
    video_bytes: bytes,
    taken: set[str],
    retryable: dict[str, Path],
) -> str:
    candidate = stem
    suffix = 1
    while candidate.casefold() in taken:
        existing = retryable.get(candidate.casefold())
        if existing is not None and existing.read_bytes() == video_bytes:
            del retryable[candidate.casefold()]
            return existing.stem
        suffix += 1
        candidate = f"{stem}-{suffix}"
    return candidate


def _with_resolved_player_id(
    request: LibraryUploadRequest, library_root: Path | None
) -> LibraryUploadRequest:
    explicit = request.player_id.strip()
    if explicit:
        return replace(request, player_id=require_path_id(explicit, "player_id"))
    player_id = resolve_player_id(request.player_name, load_library_players(library_root))
    return replace(request, player_id=player_id)


def _sidecar_payload(request: LibraryUploadRequest, clip: LibraryUploadClip) -> _SidecarPayload:
    sidecar = parse_inbox_sidecar(
        {
            "player_id": request.player_id,
            "player_name": request.player_name,
            "source_type": request.source_type,
            "shooting_side": request.shooting_side,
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
