"""Library ingest request parsing and live or fixture ingest runs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from hoop_vision.api.payloads import library_ingest_result_payload
from hoop_vision.app.pipeline import (
    FIXTURE_FPS,
    FIXTURE_MODEL_HASHES,
    FIXTURE_MODEL_IDS,
    fixture_mode,
    fixture_pose_arrays,
)
from hoop_vision.data.paths import resolve_data_roots, resolve_inbox_root, resolve_library_root
from hoop_vision.data.records import load_shot, save_shot
from hoop_vision.data.schema import ShotRecord
from hoop_vision.library.ingest import InboxProcessClip
from hoop_vision.library.upload import (
    LibraryRangeSource,
    LibraryUploadClip,
    LibraryUploadError,
    LibraryUploadRequest,
    ingest_library_upload,
    pair_library_upload_clips,
    parse_range_fields,
)
from hoop_vision.match.build import LibraryClip
from hoop_vision.shot.features import analyze_shot, write_shot_features

_MIRRORED_JOINTS = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)


def parse_library_range_source(
    videos: Sequence[tuple[str, bytes]],
    ranges_json: str,
) -> LibraryRangeSource:
    """Validate range ingest shape without decoding or cutting the source."""
    if len(videos) != 1:
        raise LibraryUploadError("range ingest requires exactly one uploaded file")
    try:
        ranges = json.loads(ranges_json)
    except json.JSONDecodeError as exc:
        raise LibraryUploadError("ranges must be valid JSON") from exc
    if not isinstance(ranges, list):
        raise LibraryUploadError("ranges must be a JSON array")
    if not ranges:
        raise LibraryUploadError("ranges must contain at least one clip")
    filename, video_bytes = videos[0]
    if not video_bytes:
        raise LibraryUploadError("library upload requires at least one clip")
    if not filename.lower().endswith(".mp4"):
        raise LibraryUploadError(f"clip {filename!r} must be an .mp4 file")
    parsed: list[dict[str, object]] = []
    for raw_range in ranges:
        if not isinstance(raw_range, dict):
            raise LibraryUploadError("each ranges entry must be an object")
        parse_range_fields(raw_range)
        parsed.append(raw_range)
    return LibraryRangeSource(filename=filename, video_bytes=video_bytes, ranges=tuple(parsed))


def parse_library_clips(
    videos: Sequence[tuple[str, bytes]],
    clips_json: str,
) -> tuple[LibraryUploadClip, ...]:
    """Pair uploaded videos with the JSON array of per-clip lock cues."""
    if not videos:
        raise LibraryUploadError("library upload requires at least one file")
    try:
        clip_cues = json.loads(clips_json)
    except json.JSONDecodeError as exc:
        raise LibraryUploadError("clips must be valid JSON") from exc
    if not isinstance(clip_cues, list):
        raise LibraryUploadError("clips must be a JSON array")
    return pair_library_upload_clips(videos, clip_cues)


def run_library_ingest(request: LibraryUploadRequest) -> dict[str, object]:
    """Write and ingest a library upload, using synthetic shots in fixture mode."""
    processed_root, catalog_path = resolve_data_roots()
    fixture = fixture_mode()
    upload = ingest_library_upload(
        request,
        inbox_root=resolve_inbox_root(),
        library_root=resolve_library_root(),
        processed_root=processed_root,
        catalog_path=catalog_path,
        process_clip=(_fixture_processor(processed_root, catalog_path) if fixture else None),
        uploaded_only=fixture,
    )
    return library_ingest_result_payload(upload)


def _fixture_processor(processed_root: Path, catalog_path: Path) -> InboxProcessClip:
    def process_clip(clip: LibraryClip, video_path: Path) -> ShotRecord:
        pose = fixture_pose_arrays()
        if clip.shooting_side == "left":
            for key in ("keypoints_3d", "keypoints_2d"):
                pose[key] = pose[key][:, _MIRRORED_JOINTS]
        record = save_shot(
            clip.shot_id,
            pose["keypoints_3d"],
            pose["keypoints_2d"],
            pose["scores"],
            pose["timestamps"],
            source_type=clip.source_type,
            fps=FIXTURE_FPS,
            player_name=clip.player_name,
            labels={"player_id": clip.player_id},
            model_ids=FIXTURE_MODEL_IDS,
            model_hashes=FIXTURE_MODEL_HASHES,
            processed_root=processed_root,
            catalog_path=catalog_path,
        )
        write_shot_features(record.record_dir, analyze_shot(record, clip.shooting_side))
        return load_shot(
            record.meta.shot_id,
            record.meta.run_id,
            processed_root=processed_root,
            catalog_path=catalog_path,
        )

    return process_clip
