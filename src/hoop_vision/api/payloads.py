"""JSON serializers for upload jobs, catalog rows, pose playback, and status."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from hoop_vision.app.pipeline import UploadResult
from hoop_vision.app.view import quality_warning
from hoop_vision.data.playback import pose_playback_arrays
from hoop_vision.data.schema import CatalogRow, ShotMeta, ShotRecord
from hoop_vision.library.upload import LibraryUploadResult
from hoop_vision.match.library import LibraryPlayer, load_library
from hoop_vision.match.match import CoachingDeltas, MatchResult


def ndarray_to_nested_list(array: np.ndarray) -> list[Any]:
    """Convert a numpy array to JSON-safe nested lists."""
    return np.asarray(array).tolist()


def coaching_deltas_payload(deltas: CoachingDeltas) -> dict[str, object]:
    """Serialize numeric coaching deltas and note strings."""
    return {
        "hip_drop": float(deltas.hip_drop),
        "stance_width": float(deltas.stance_width),
        "knee_flexion_mean": float(deltas.knee_flexion_mean),
        "elbow_flare": float(deltas.elbow_flare),
        "set_point_height": float(deltas.set_point_height),
        "release_angle": float(deltas.release_angle),
        "wrist_path_mean": float(deltas.wrist_path_mean),
        "coaching": list(deltas.coaching),
    }


def match_payload(match: MatchResult) -> dict[str, object]:
    """Serialize Base/Upper match ids, distances, and deltas."""
    return {
        "base_player_id": match.base_player_id,
        "upper_player_id": match.upper_player_id,
        "base_distance": float(match.base_distance),
        "upper_distance": float(match.upper_distance),
        "deltas": coaching_deltas_payload(match.deltas),
    }


def upload_result_payload(result: UploadResult) -> dict[str, object]:
    """Serialize a completed upload for GET /uploads/{job_id}."""
    record = result.record
    joints, scores, timestamps = pose_playback_arrays(record)
    warning = quality_warning(result.quality_flags, result.labels)
    match_keypoints = result.match_keypoints_2d
    match_scores = result.match_scores
    return {
        "shot_id": record.meta.shot_id,
        "run_id": record.meta.run_id,
        "match": match_payload(result.match),
        "quality_flags": list(result.quality_flags),
        "labels": dict(result.labels),
        "warning": warning,
        "match_pose_placeholder": result.match_pose_placeholder,
        "match_pose_player_id": result.match_pose_player_id,
        "phases": dict(result.phases),
        "fps": float(record.meta.fps),
        "keypoints_2d": ndarray_to_nested_list(joints),
        "scores": ndarray_to_nested_list(scores),
        "timestamps": ndarray_to_nested_list(timestamps),
        "match_keypoints_2d": (
            None if match_keypoints is None else ndarray_to_nested_list(match_keypoints)
        ),
        "match_scores": (None if match_scores is None else ndarray_to_nested_list(match_scores)),
    }


def catalog_row_payload(row: CatalogRow) -> dict[str, object]:
    """Serialize one catalog row without the host record_dir path."""
    return {
        "shot_id": row.shot_id,
        "run_id": row.run_id,
        "schema_version": row.schema_version,
        "pipeline_version": row.pipeline_version,
        "source_type": row.source_type,
        "player_name": row.player_name,
        "fps": float(row.fps),
        "frame_count": row.frame_count,
        "quality_flags": list(row.quality_flags),
        "labels": dict(row.labels),
        "created_at": row.created_at,
    }


def shot_meta_payload(meta: ShotMeta) -> dict[str, object]:
    """Serialize shot metadata fields from meta.json."""
    return {
        "schema_version": meta.schema_version,
        "pipeline_version": meta.pipeline_version,
        "git_sha": meta.git_sha,
        "git_dirty": meta.git_dirty,
        "run_id": meta.run_id,
        "shot_id": meta.shot_id,
        "source_type": meta.source_type,
        "player_name": meta.player_name,
        "fps": float(meta.fps),
        "frame_count": meta.frame_count,
        "camera_notes": meta.camera_notes,
        "model_ids": meta.model_ids.as_dict(),
        "model_hashes": meta.model_hashes.as_dict(),
        "quality_flags": list(meta.quality_flags),
        "labels": dict(meta.labels),
        "created_at": meta.created_at,
    }


def shot_detail_payload(record: ShotRecord) -> dict[str, object]:
    """Serialize loaded shot meta plus shot.json features."""
    features = record.shot
    return {
        **shot_meta_payload(record.meta),
        "phases": dict(features.phases),
        "base_features": dict(features.base_features),
        "upper_features": dict(features.upper_features),
        "match": dict(features.match),
    }


def pose_endpoint_payload(record: ShotRecord) -> dict[str, object]:
    """Serialize pose playback arrays for a stored shot."""
    joints, scores, timestamps = pose_playback_arrays(record)
    return {
        "shot_id": record.meta.shot_id,
        "run_id": record.meta.run_id,
        "fps": float(record.meta.fps),
        "keypoints_2d": ndarray_to_nested_list(joints),
        "scores": ndarray_to_nested_list(scores),
        "timestamps": ndarray_to_nested_list(timestamps),
    }


def library_players_payload(players: Sequence[LibraryPlayer]) -> list[dict[str, str]]:
    """Serialize library player ids and names."""
    return [
        {"player_id": player.player_id, "player_name": player.player_name} for player in players
    ]


def library_ingest_result_payload(upload: LibraryUploadResult) -> dict[str, object]:
    """Serialize an upload's ingest report and the players from the rewritten library index."""
    report = upload.report
    statuses: dict[tuple[str, str], str] = {}
    for clip in report.clips:
        key = (os.path.normcase(clip.player_id), os.path.normcase(clip.clip_stem))
        statuses.setdefault(key, clip.status)
    index_path = report.library_index_path
    players = [] if index_path is None else load_library(index_path.parent)
    return {
        "accepted": report.accepted,
        "rejected": report.rejected,
        "skipped": report.skipped,
        "failed": report.failed,
        "clips": [
            {
                "player_id": clip.player_id,
                "clip_stem": clip.clip_stem,
                "status": clip.status,
                "shot_id": clip.shot_id,
                "run_id": clip.run_id,
                "reason": clip.reason,
            }
            for clip in report.clips
        ],
        "uploaded_statuses": [
            statuses[(os.path.normcase(path.parent.name), os.path.normcase(path.stem))]
            for path in upload.video_paths
        ],
        "players": library_players_payload(players),
        "library_written": index_path is not None,
    }
