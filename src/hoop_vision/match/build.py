"""Build library.json from a clip manifest and processed shot records."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.data.paths import resolve_builder_roots
from hoop_vision.data.records import load_shot, save_shot
from hoop_vision.data.schema import (
    ShotFeatures,
    ShotRecord,
    parse_source_type,
)
from hoop_vision.ingest.clip_lock import lock_and_crop_frames
from hoop_vision.ingest.detect import (
    BALL_WEIGHTS_NAME,
    PLAYERS_WEIGHTS_NAME,
    resolve_model_root,
)
from hoop_vision.match.library import build_library_from_records
from hoop_vision.pose.extract import (
    POSE_MODEL_ID,
    estimate_crop_pose,
    extract_pose_in_roi,
    load_rtmw3d,
    pose_quality_flags,
    pose_weights_path,
    read_video_frames,
)
from hoop_vision.pose.smooth import smooth_joints
from hoop_vision.qa.metrics import pose_coverage
from hoop_vision.qa.thresholds import DEFAULT_THRESHOLDS
from hoop_vision.shot.features import analyze_shot, write_shot_features
from hoop_vision.versioning import file_sha256

LIBRARY_DETECTOR_ID = "basketball-players"
ProcessClip = Callable[["LibraryClip"], ShotRecord]


@dataclass(frozen=True, slots=True)
class LibraryClip:
    """One library shooter clip listed in manifest.json."""

    player_id: str
    player_name: str
    clip: str
    shot_id: str
    source_type: str
    shooting_side: str


def load_library_manifest(manifest_path: Path) -> list[LibraryClip]:
    """Return library clips from manifest.json."""
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or "players" not in payload:
        raise ValueError("manifest.json must contain a players list")
    players_raw = payload["players"]
    if not isinstance(players_raw, list):
        raise ValueError("manifest.json players must be a list")
    return [_clip_from_mapping(item) for item in players_raw]


def build_library(
    library_root: Path,
    manifest_path: Path,
    *,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
    process_clip: ProcessClip | None = None,
) -> Path:
    """Process each manifest clip and write library.json."""
    root = Path(library_root)
    clips = load_library_manifest(manifest_path)
    records: list[ShotRecord] = []
    processor = (
        process_clip
        if process_clip is not None
        else _default_processor(
            root,
            processed_root,
            catalog_path,
        )
    )
    for clip in clips:
        video_path = root / clip.clip
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        records.append(processor(clip))
    return build_library_from_records(root, records)


def process_library_clip(
    clip: LibraryClip,
    video_path: Path,
    *,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
) -> ShotRecord:
    """Lock, pose, catalog, and analyze one library clip."""
    processed_dir, catalog_file = resolve_builder_roots(
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    frames, fps = read_video_frames(video_path)
    height, width = frames[0].shape[:2]
    crop_boxes = lock_and_crop_frames(frames, clip.source_type, width, height)
    model = load_rtmw3d()

    def estimator(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return estimate_crop_pose(model, crop_bgr)

    keypoints_3d, keypoints_2d, scores = extract_pose_in_roi(frames, crop_boxes, estimator)
    timestamps = np.arange(len(frames), dtype=np.float32) / float(fps)
    flags = list(pose_quality_flags(scores, crop_boxes, width, height))
    coverage = pose_coverage(scores, DEFAULT_THRESHOLDS.min_joint_score)
    if coverage < DEFAULT_THRESHOLDS.min_pose_coverage:
        flags.append("occluded")
    record = save_shot(
        clip.shot_id,
        keypoints_3d,
        keypoints_2d,
        scores,
        timestamps,
        source_type=clip.source_type,
        fps=float(fps),
        player_name=clip.player_name,
        quality_flags=flags,
        labels={"player_id": clip.player_id},
        model_ids={"detector": LIBRARY_DETECTOR_ID, "pose": POSE_MODEL_ID},
        model_hashes=_model_hashes(),
        keypoints_3d_smooth=smooth_joints(keypoints_3d),
        keypoints_2d_smooth=smooth_joints(keypoints_2d),
        processed_root=processed_dir,
        catalog_path=catalog_file,
    )
    loaded = load_shot(
        record.meta.shot_id,
        record.meta.run_id,
        processed_root=processed_dir,
        catalog_path=catalog_file,
    )
    features = analyze_shot(loaded, shooting_side=clip.shooting_side)
    write_shot_features(
        loaded.record_dir,
        ShotFeatures(
            phases=features.phases,
            base_features=features.base_features,
            upper_features=features.upper_features,
            match={},
        ),
    )
    return load_shot(
        loaded.meta.shot_id,
        loaded.meta.run_id,
        processed_root=processed_dir,
        catalog_path=catalog_file,
    )


def _default_processor(
    library_root: Path,
    processed_root: Path | None,
    catalog_path: Path | None,
) -> ProcessClip:
    def process_clip(clip: LibraryClip) -> ShotRecord:
        return process_library_clip(
            clip,
            library_root / clip.clip,
            processed_root=processed_root,
            catalog_path=catalog_path,
        )

    return process_clip


def _clip_from_mapping(payload: object) -> LibraryClip:
    if not isinstance(payload, Mapping):
        raise ValueError("manifest player must be an object")
    player_id = str(payload.get("player_id", "")).strip()
    if not player_id:
        raise ValueError("manifest player missing player_id")
    clip = str(payload.get("clip", "")).strip()
    if not clip:
        raise ValueError(f"manifest player {player_id} missing clip")
    shot_id = str(payload.get("shot_id", "")).strip() or Path(clip).stem
    source_type = parse_source_type(str(payload.get("source_type", "phone")))
    shooting_side = str(payload.get("shooting_side", "right")).strip() or "right"
    if shooting_side not in {"right", "left"}:
        raise ValueError('shooting_side must be "right" or "left"')
    player_name = str(payload.get("player_name", player_id)).strip() or player_id
    return LibraryClip(
        player_id=player_id,
        player_name=player_name,
        clip=clip,
        shot_id=shot_id,
        source_type=source_type,
        shooting_side=shooting_side,
    )


def _model_hashes() -> dict[str, str]:
    model_root = resolve_model_root()
    digest = hashlib.sha256()
    digest.update(file_sha256(model_root / PLAYERS_WEIGHTS_NAME).encode("ascii"))
    digest.update(file_sha256(model_root / BALL_WEIGHTS_NAME).encode("ascii"))
    return {
        "detector": digest.hexdigest(),
        "pose": file_sha256(pose_weights_path()),
    }
