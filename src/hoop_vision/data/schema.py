"""On-disk shot record types and pose array validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hoop_vision.versioning import SCHEMA_VERSION

DEFAULT_JOINT_COUNT = 17
DEFAULT_PROCESSED_ROOT = Path("data/processed")
DEFAULT_CATALOG_PATH = Path("data/catalog/shots.sqlite")
SOURCE_TYPES = frozenset({"broadcast", "phone"})
LABEL_KEYS = frozenset({"player_id", "shot_type", "make_miss", "camera_view"})
POSE_KEYS = ("keypoints_3d", "keypoints_2d", "scores", "timestamps")
REQUIRED_META_KEYS = (
    "schema_version",
    "pipeline_version",
    "git_sha",
    "git_dirty",
    "run_id",
    "shot_id",
    "source_type",
    "player_name",
    "fps",
    "frame_count",
    "camera_notes",
    "model_ids",
    "model_hashes",
    "quality_flags",
    "labels",
    "created_at",
)


class UnsupportedSchemaError(ValueError):
    """Raised when a record schema_version is newer than this package."""


@dataclass(frozen=True, slots=True)
class ModelPair:
    """Detector and pose model identifiers or hashes."""

    detector: str
    pose: str

    def as_dict(self) -> dict[str, str]:
        """Return a JSON-ready mapping."""
        return {"detector": self.detector, "pose": self.pose}


@dataclass(frozen=True, slots=True)
class ShotMeta:
    """Versioned metadata stored in meta.json."""

    schema_version: int
    pipeline_version: str
    git_sha: str
    git_dirty: bool
    run_id: str
    shot_id: str
    source_type: str
    player_name: str | None
    fps: float
    frame_count: int
    camera_notes: str
    model_ids: ModelPair
    model_hashes: ModelPair
    quality_flags: tuple[str, ...]
    labels: dict[str, str]
    created_at: str

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping of required meta.json fields."""
        return {
            "schema_version": self.schema_version,
            "pipeline_version": self.pipeline_version,
            "git_sha": self.git_sha,
            "git_dirty": self.git_dirty,
            "run_id": self.run_id,
            "shot_id": self.shot_id,
            "source_type": self.source_type,
            "player_name": self.player_name,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "camera_notes": self.camera_notes,
            "model_ids": self.model_ids.as_dict(),
            "model_hashes": self.model_hashes.as_dict(),
            "quality_flags": list(self.quality_flags),
            "labels": dict(self.labels),
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class ShotFeatures:
    """Stub shot.json payload: phases, Base/Upper features, and match."""

    phases: dict[str, object]
    base_features: dict[str, object]
    upper_features: dict[str, object]
    match: dict[str, object]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping."""
        return {
            "phases": dict(self.phases),
            "base_features": dict(self.base_features),
            "upper_features": dict(self.upper_features),
            "match": dict(self.match),
        }


@dataclass(frozen=True, slots=True)
class ShotRecord:
    """Loaded shot: metadata, pose arrays, and shot.json payload."""

    meta: ShotMeta
    keypoints_3d: np.ndarray
    keypoints_2d: np.ndarray
    scores: np.ndarray
    timestamps: np.ndarray
    shot: ShotFeatures
    record_dir: Path
    keypoints_3d_smooth: np.ndarray | None = None
    keypoints_2d_smooth: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class CatalogRow:
    """One catalog index row for a processed run."""

    shot_id: str
    run_id: str
    schema_version: int
    pipeline_version: str
    source_type: str
    player_name: str | None
    fps: float
    frame_count: int
    quality_flags: tuple[str, ...]
    labels: dict[str, str]
    created_at: str
    record_dir: str


def empty_shot_features() -> ShotFeatures:
    """Return an empty shot.json stub."""
    return ShotFeatures(phases={}, base_features={}, upper_features={}, match={})


def empty_model_pair() -> ModelPair:
    """Return empty detector/pose strings."""
    return ModelPair(detector="", pose="")


def require_path_id(value: str, name: str) -> str:
    """Reject empty ids and ids that are not a single path segment."""
    if not value or Path(value).name != value or value in {".", ".."}:
        raise ValueError(f"{name} must be a single non-empty path segment")
    return value


def parse_model_pair(value: Mapping[str, str] | None) -> ModelPair:
    """Parse detector/pose strings, defaulting to empty."""
    if value is None:
        return empty_model_pair()
    return ModelPair(detector=str(value.get("detector", "")), pose=str(value.get("pose", "")))


def parse_required_model_pair(value: object, name: str) -> ModelPair:
    """Parse a meta.json model object that must include detector and pose."""
    if not isinstance(value, Mapping):
        raise ValueError(f"meta.json {name} must be an object")
    missing = [key for key in ("detector", "pose") if key not in value]
    if missing:
        raise ValueError(f"meta.json {name} missing required fields: {missing}")
    return ModelPair(detector=str(value["detector"]), pose=str(value["pose"]))


def parse_labels(value: Mapping[str, str] | None) -> dict[str, str]:
    """Keep only known optional label keys."""
    if not value:
        return {}
    labels: dict[str, str] = {}
    for key, item in value.items():
        if key not in LABEL_KEYS:
            raise ValueError(f"unknown label key: {key}")
        labels[key] = str(item)
    return labels


def parse_quality_flags(value: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize quality flags to a tuple of strings."""
    if not value:
        return ()
    return tuple(str(flag) for flag in value)


def parse_source_type(source_type: str) -> str:
    """Accept only broadcast or phone sources."""
    if source_type not in SOURCE_TYPES:
        raise ValueError('source_type must be "broadcast" or "phone"')
    return source_type


def as_float32(array: np.ndarray) -> np.ndarray:
    """Copy an array as contiguous float32."""
    return np.ascontiguousarray(array, dtype=np.float32)


def validate_pose_arrays(
    keypoints_3d: np.ndarray,
    keypoints_2d: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    keypoints_3d_smooth: np.ndarray | None = None,
    keypoints_2d_smooth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Validate shapes and return float32 copies of pose arrays."""
    kp3 = as_float32(keypoints_3d)
    kp2 = as_float32(keypoints_2d)
    score_arr = as_float32(scores)
    times = as_float32(timestamps)

    if times.ndim != 1:
        raise ValueError("timestamps must have shape [T]")
    frame_count = int(times.shape[0])
    if kp3.ndim != 3 or kp3.shape[0] != frame_count or kp3.shape[2] != 3:
        raise ValueError("keypoints_3d must have shape [T, J, 3]")
    joint_count = int(kp3.shape[1])
    if kp2.shape != (frame_count, joint_count, 2):
        raise ValueError("keypoints_2d must have shape [T, J, 2]")
    if score_arr.shape != (frame_count, joint_count):
        raise ValueError("scores must have shape [T, J]")

    smooth_3d = _optional_smooth(
        keypoints_3d_smooth, (frame_count, joint_count, 3), "keypoints_3d_smooth"
    )
    smooth_2d = _optional_smooth(
        keypoints_2d_smooth, (frame_count, joint_count, 2), "keypoints_2d_smooth"
    )
    return kp3, kp2, score_arr, times, smooth_3d, smooth_2d


def _optional_smooth(
    array: np.ndarray | None,
    shape: tuple[int, ...],
    name: str,
) -> np.ndarray | None:
    if array is None:
        return None
    converted = as_float32(array)
    if converted.shape != shape:
        raise ValueError(f"{name} must have shape {list(shape)}")
    return converted


def meta_from_mapping(payload: Mapping[str, object]) -> ShotMeta:
    """Build ShotMeta from a decoded meta.json object."""
    missing = [key for key in REQUIRED_META_KEYS if key not in payload]
    if missing:
        raise ValueError(f"meta.json missing required fields: {missing}")

    version = payload["schema_version"]
    if not isinstance(version, int):
        raise ValueError("meta.json schema_version must be an int")
    if version > SCHEMA_VERSION:
        raise UnsupportedSchemaError(
            f"Unsupported schema_version {version}; this package supports up to {SCHEMA_VERSION}"
        )

    labels_raw = payload["labels"]
    if not isinstance(labels_raw, Mapping):
        raise ValueError("meta.json labels must be an object")
    flags_raw = payload["quality_flags"]
    if not isinstance(flags_raw, list):
        raise ValueError("meta.json quality_flags must be a list")

    player_name = payload["player_name"]
    if player_name is not None:
        player_name = str(player_name)

    return ShotMeta(
        schema_version=version,
        pipeline_version=str(payload["pipeline_version"]),
        git_sha=str(payload["git_sha"]),
        git_dirty=bool(payload["git_dirty"]),
        run_id=str(payload["run_id"]),
        shot_id=str(payload["shot_id"]),
        source_type=parse_source_type(str(payload["source_type"])),
        player_name=player_name,
        fps=float(payload["fps"]),
        frame_count=int(payload["frame_count"]),
        camera_notes=str(payload["camera_notes"]),
        model_ids=parse_required_model_pair(payload["model_ids"], "model_ids"),
        model_hashes=parse_required_model_pair(payload["model_hashes"], "model_hashes"),
        quality_flags=parse_quality_flags([str(flag) for flag in flags_raw]),
        labels=parse_labels({str(key): str(item) for key, item in labels_raw.items()}),
        created_at=str(payload["created_at"]),
    )


def shot_features_from_mapping(payload: Mapping[str, object]) -> ShotFeatures:
    """Build ShotFeatures from a decoded shot.json object."""
    return ShotFeatures(
        phases=_object_dict(payload.get("phases")),
        base_features=_object_dict(payload.get("base_features")),
        upper_features=_object_dict(payload.get("upper_features")),
        match=_object_dict(payload.get("match")),
    )


def _object_dict(value: object) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("shot.json fields must be objects")
    return {str(key): item for key, item in value.items()}
