"""Batch-ingest licensed inbox clips and rebuild library.json from accepted records."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path

from hoop_vision.data.paths import (
    resolve_builder_roots,
    resolve_inbox_root,
    resolve_library_root,
)
from hoop_vision.data.records import load_shot
from hoop_vision.data.schema import ShotRecord, UnsupportedSchemaError, require_path_id
from hoop_vision.ingest.detect import BasketballDetector, load_basketball_detector
from hoop_vision.library.ledger import LEDGER_NAME, IngestLedger, LedgerEntry
from hoop_vision.library.scanner import InboxClip, scan_inbox
from hoop_vision.library.sidecar import SidecarError, load_inbox_sidecar
from hoop_vision.match.build import LibraryClip, process_library_clip
from hoop_vision.match.library import build_library_from_records, write_library_players
from hoop_vision.pose.extract import load_rtmw3d
from hoop_vision.versioning import PIPELINE_VERSION, file_sha256, new_run_id

DEFAULT_REPORT_ROOT = Path("artifacts/library_ingest")
InboxProcessClip = Callable[[LibraryClip, Path], ShotRecord]
_ACCEPTED_LOAD_ERRORS = (
    FileNotFoundError,
    OSError,
    ValueError,
    KeyError,
    json.JSONDecodeError,
    zipfile.BadZipFile,
    UnsupportedSchemaError,
)


@dataclass(frozen=True, slots=True)
class ClipOutcome:
    """Per-clip ingest result written to report.json."""

    player_id: str
    clip_stem: str
    status: str
    content_hash: str
    shot_id: str | None = None
    run_id: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class IngestReport:
    """Counts, per-clip outcomes, and output paths for one inbox ingest run."""

    run_id: str
    accepted: int
    rejected: int
    skipped: int
    failed: int
    clips: tuple[ClipOutcome, ...]
    report_path: Path
    library_index_path: Path | None


def ingest_inbox(
    *,
    inbox_root: Path | None = None,
    library_root: Path | None = None,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
    report_root: Path | None = None,
    process_clip: InboxProcessClip | None = None,
    only_videos: Collection[Path] | None = None,
) -> IngestReport:
    """Scan the inbox, isolate clip failures, and rebuild library.json from accepted records.

    When only_videos is given, clips outside that set are left untouched.
    """
    inbox = Path(inbox_root) if inbox_root is not None else resolve_inbox_root()
    library = Path(library_root) if library_root is not None else resolve_library_root()
    processed_dir, catalog_file = resolve_builder_roots(
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    reports = Path(report_root) if report_root is not None else DEFAULT_REPORT_ROOT
    run_id = new_run_id()
    ledger = IngestLedger.load(library / LEDGER_NAME)
    processor = (
        process_clip
        if process_clip is not None
        else _default_processor(
            processed_dir,
            catalog_file,
        )
    )
    outcomes: list[ClipOutcome] = []
    for clip in scan_inbox(inbox):
        if only_videos is not None and clip.video_path not in only_videos:
            continue
        outcomes.append(
            _ingest_one_clip(
                clip,
                ledger=ledger,
                processor=processor,
                processed_root=processed_dir,
                catalog_path=catalog_file,
            )
        )
    library_index: Path | None = None
    rebuild_error: str | None = None
    try:
        library_index, omitted = _rebuild_library(
            library,
            ledger,
            processed_root=processed_dir,
            catalog_path=catalog_file,
        )
        seen_hashes = {outcome.content_hash for outcome in outcomes}
        outcomes.extend(outcome for outcome in omitted if outcome.content_hash not in seen_hashes)
    except Exception as exc:
        rebuild_error = str(exc)
        raise
    finally:
        report_path = _write_report(
            reports / run_id,
            run_id,
            outcomes,
            library_index,
            rebuild_error=rebuild_error,
        )
    return _report_from_outcomes(run_id, outcomes, report_path, library_index)


def _ingest_one_clip(
    clip: InboxClip,
    *,
    ledger: IngestLedger,
    processor: InboxProcessClip,
    processed_root: Path,
    catalog_path: Path,
) -> ClipOutcome:
    content_hash = clip_content_hash(clip.video_path, clip.sidecar_path)
    skipped = ledger.skip_entry(content_hash, PIPELINE_VERSION)
    if skipped is not None and _skip_is_valid(
        skipped, processed_root=processed_root, catalog_path=catalog_path
    ):
        return ClipOutcome(
            player_id=clip.player_id,
            clip_stem=clip.clip_stem,
            status="skipped",
            content_hash=content_hash,
            shot_id=skipped.shot_id,
            run_id=skipped.run_id,
            reason=skipped.reason,
        )
    if clip.video_path is None:
        return _reject(clip, ledger, content_hash, "missing video")
    if clip.sidecar_path is None:
        return _reject(clip, ledger, content_hash, "missing sidecar")
    try:
        sidecar = load_inbox_sidecar(clip.sidecar_path, folder_player_id=clip.player_id)
    except SidecarError as exc:
        return _reject(clip, ledger, content_hash, str(exc))
    try:
        shot_id = require_path_id(f"{sidecar.player_id}-{clip.clip_stem}", "shot_id")
    except ValueError as exc:
        return _reject(clip, ledger, content_hash, str(exc))
    library_clip = LibraryClip(
        player_id=sidecar.player_id,
        player_name=sidecar.player_name,
        clip=clip.video_path.name,
        shot_id=shot_id,
        source_type=sidecar.source_type,
        shooting_side=sidecar.shooting_side,
        click_xy=sidecar.lock_cues.click_xy,
        click_frame=sidecar.lock_cues.click_frame,
        jersey_number=sidecar.lock_cues.jersey_number,
        team_color=sidecar.lock_cues.team_color,
    )
    try:
        record = processor(library_clip, clip.video_path)
    except Exception as exc:
        return _record_status(
            clip,
            ledger,
            content_hash,
            status="failed",
            reason=str(exc),
        )
    if not record.shot.base_features or not record.shot.upper_features:
        return _reject(clip, ledger, content_hash, "missing Base or Upper features")
    outcome = ClipOutcome(
        player_id=clip.player_id,
        clip_stem=clip.clip_stem,
        status="accepted",
        content_hash=content_hash,
        shot_id=record.meta.shot_id,
        run_id=record.meta.run_id,
    )
    ledger.upsert(
        LedgerEntry(
            content_hash=content_hash,
            pipeline_version=PIPELINE_VERSION,
            status="accepted",
            player_id=clip.player_id,
            clip_stem=clip.clip_stem,
            shot_id=record.meta.shot_id,
            run_id=record.meta.run_id,
        )
    )
    ledger.save()
    return outcome


def _reject(
    clip: InboxClip,
    ledger: IngestLedger,
    content_hash: str,
    reason: str,
) -> ClipOutcome:
    return _record_status(clip, ledger, content_hash, status="rejected", reason=reason)


def _record_status(
    clip: InboxClip,
    ledger: IngestLedger,
    content_hash: str,
    *,
    status: str,
    reason: str,
) -> ClipOutcome:
    ledger.upsert(
        LedgerEntry(
            content_hash=content_hash,
            pipeline_version=PIPELINE_VERSION,
            status=status,
            player_id=clip.player_id,
            clip_stem=clip.clip_stem,
            reason=reason,
        )
    )
    ledger.save()
    return ClipOutcome(
        player_id=clip.player_id,
        clip_stem=clip.clip_stem,
        status=status,
        content_hash=content_hash,
        reason=reason,
    )


def _rebuild_library(
    library_root: Path,
    ledger: IngestLedger,
    *,
    processed_root: Path,
    catalog_path: Path,
) -> tuple[Path | None, list[ClipOutcome]]:
    accepted = ledger.accepted_for(PIPELINE_VERSION)
    if not accepted:
        return None, []
    records: list[ShotRecord] = []
    omitted: list[ClipOutcome] = []
    for entry in accepted:
        record, reason = _try_load_accepted_record(
            entry, processed_root=processed_root, catalog_path=catalog_path
        )
        if record is None:
            omitted.append(_unloadable_accepted_outcome(entry, reason))
            continue
        records.append(record)
    if not records:
        return write_library_players(library_root, ()), omitted
    return build_library_from_records(library_root, records), omitted


def _skip_is_valid(
    entry: LedgerEntry,
    *,
    processed_root: Path,
    catalog_path: Path,
) -> bool:
    if entry.status != "accepted":
        return True
    return (
        _load_accepted_record(entry, processed_root=processed_root, catalog_path=catalog_path)
        is not None
    )


def _load_accepted_record(
    entry: LedgerEntry,
    *,
    processed_root: Path,
    catalog_path: Path,
) -> ShotRecord | None:
    """Load an accepted ledger shot, or None when ids are missing or the record cannot load."""
    record, _reason = _try_load_accepted_record(
        entry, processed_root=processed_root, catalog_path=catalog_path
    )
    return record


def _try_load_accepted_record(
    entry: LedgerEntry,
    *,
    processed_root: Path,
    catalog_path: Path,
) -> tuple[ShotRecord | None, str | None]:
    if not entry.shot_id or not entry.run_id:
        return None, "accepted record is missing shot_id or run_id"
    try:
        record = load_shot(
            entry.shot_id,
            entry.run_id,
            processed_root=processed_root,
            catalog_path=catalog_path,
        )
    except _ACCEPTED_LOAD_ERRORS as exc:
        return None, f"accepted record could not be loaded: {exc}"
    reason = _library_record_reason(record)
    if reason is not None:
        return None, reason
    return record, None


def _library_record_reason(record: ShotRecord) -> str | None:
    if not record.meta.labels.get("player_id"):
        return f"shot {record.meta.shot_id} is missing labels.player_id"
    if not record.shot.base_features or not record.shot.upper_features:
        return f"shot {record.meta.shot_id} is missing Base or Upper features"
    return None


def _unloadable_accepted_outcome(entry: LedgerEntry, reason: str | None) -> ClipOutcome:
    return ClipOutcome(
        player_id=entry.player_id,
        clip_stem=entry.clip_stem,
        status="failed",
        content_hash=entry.content_hash,
        shot_id=entry.shot_id,
        run_id=entry.run_id,
        reason=reason or "accepted record could not be loaded",
    )


def _write_report(
    run_dir: Path,
    run_id: str,
    outcomes: list[ClipOutcome],
    library_index_path: Path | None,
    rebuild_error: str | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    counts = _count_statuses(outcomes)
    payload = {
        "run_id": run_id,
        "accepted": counts["accepted"],
        "rejected": counts["rejected"],
        "skipped": counts["skipped"],
        "failed": counts["failed"],
        "library_index": str(library_index_path) if library_index_path is not None else None,
        "clips": [
            {
                "player_id": outcome.player_id,
                "clip_stem": outcome.clip_stem,
                "status": outcome.status,
                "content_hash": outcome.content_hash,
                "shot_id": outcome.shot_id,
                "run_id": outcome.run_id,
                "reason": outcome.reason,
            }
            for outcome in outcomes
        ],
    }
    if rebuild_error is not None:
        payload["rebuild_error"] = rebuild_error
    path = run_dir / "report.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _report_from_outcomes(
    run_id: str,
    outcomes: list[ClipOutcome],
    report_path: Path,
    library_index_path: Path | None,
) -> IngestReport:
    counts = _count_statuses(outcomes)
    return IngestReport(
        run_id=run_id,
        accepted=counts["accepted"],
        rejected=counts["rejected"],
        skipped=counts["skipped"],
        failed=counts["failed"],
        clips=tuple(outcomes),
        report_path=report_path,
        library_index_path=library_index_path,
    )


def _count_statuses(outcomes: list[ClipOutcome]) -> dict[str, int]:
    counts = {"accepted": 0, "rejected": 0, "skipped": 0, "failed": 0}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    return counts


def clip_content_hash(video_path: Path | None, sidecar_path: Path | None) -> str:
    """Return the ledger content hash for an inbox video and sidecar."""
    parts: list[str] = []
    for path in (video_path, sidecar_path):
        if path is not None and path.is_file() and path.stat().st_size > 0:
            parts.append(file_sha256(path))
    if not parts:
        identity = f"{video_path or ''}|{sidecar_path or ''}"
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()
    if len(parts) == 1:
        return parts[0]
    return hashlib.sha256("\n".join(parts).encode("ascii")).hexdigest()


def _default_processor(processed_root: Path, catalog_path: Path) -> InboxProcessClip:
    detector: BasketballDetector | None = None
    pose_model: object | None = None

    def process_clip(clip: LibraryClip, video_path: Path) -> ShotRecord:
        nonlocal detector, pose_model
        if detector is None:
            detector = load_basketball_detector()
        if pose_model is None:
            pose_model = load_rtmw3d()
        return process_library_clip(
            clip,
            video_path,
            processed_root=processed_root,
            catalog_path=catalog_path,
            detector=detector,
            pose_model=pose_model,
        )

    return process_clip
