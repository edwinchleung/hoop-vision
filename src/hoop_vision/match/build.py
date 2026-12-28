"""Build library.json from a clip manifest and processed shot records."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from hoop_vision.data.paths import resolve_builder_roots
from hoop_vision.data.records import load_shot, save_shot
from hoop_vision.data.schema import (
    ShotFeatures,
    ShotRecord,
    parse_source_type,
)
from hoop_vision.ingest.cues import LockCueError, optional_lock_cues_from_mapping
from hoop_vision.ingest.detect import (
    BasketballDetector,
    load_basketball_detector,
    model_weight_hashes,
)
from hoop_vision.match.library import build_library_from_records
from hoop_vision.ingest.clip_lock import save_shooter_lock_snapshot
from hoop_vision.pose.clip import extract_clip_pose
from hoop_vision.pose.extract import POSE_MODEL_ID, load_rtmw3d
from hoop_vision.shot.features import analyze_shot, write_shot_features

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
    click_xy: tuple[float, float] | None = None
    click_frame: int = 0
    jersey_number: int | None = None
    team_color: str | None = None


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
    detector: BasketballDetector | None = None,
    pose_model: object | None = None,
) -> ShotRecord:
    """Lock, pose, catalog, and analyze one library clip."""
    processed_dir, catalog_file = resolve_builder_roots(
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    pose, fps, flags, lock_snapshot = extract_clip_pose(
        video_path,
        clip.source_type,
        click_xy=clip.click_xy,
        click_frame=clip.click_frame,
        jersey_number=clip.jersey_number,
        team_color=clip.team_color,
        detector=detector,
        pose_model=pose_model,
    )
    record = save_shot(
        clip.shot_id,
        pose["keypoints_3d"],
        pose["keypoints_2d"],
        pose["scores"],
        pose["timestamps"],
        source_type=clip.source_type,
        fps=fps,
        player_name=clip.player_name,
        quality_flags=list(flags),
        labels={"player_id": clip.player_id},
        model_ids={"detector": LIBRARY_DETECTOR_ID, "pose": POSE_MODEL_ID},
        model_hashes=model_weight_hashes(),
        keypoints_3d_smooth=pose["keypoints_3d_smooth"],
        keypoints_2d_smooth=pose["keypoints_2d_smooth"],
        processed_root=processed_dir,
        catalog_path=catalog_file,
    )
    if lock_snapshot is not None:
        save_shooter_lock_snapshot(
            record.meta.shot_id,
            record.meta.run_id,
            lock_snapshot,
            processed_root=processed_dir,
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
    detector: BasketballDetector | None = None
    pose_model: object | None = None

    def process_clip(clip: LibraryClip) -> ShotRecord:
        nonlocal detector, pose_model
        if detector is None:
            detector = load_basketball_detector()
        if pose_model is None:
            pose_model = load_rtmw3d()
        return process_library_clip(
            clip,
            library_root / clip.clip,
            processed_root=processed_root,
            catalog_path=catalog_path,
            detector=detector,
            pose_model=pose_model,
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
    try:
        cues = optional_lock_cues_from_mapping(dict(payload))
    except LockCueError as exc:
        raise ValueError(str(exc)) from exc
    return LibraryClip(
        player_id=player_id,
        player_name=player_name,
        clip=clip,
        shot_id=shot_id,
        source_type=source_type,
        shooting_side=shooting_side,
        click_xy=cues.click_xy,
        click_frame=cues.click_frame,
        jersey_number=cues.jersey_number,
        team_color=cues.team_color,
    )
