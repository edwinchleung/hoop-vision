"""Single source of visual QA pass/fail thresholds."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class QaThresholds:
    """Numeric limits used to accept or reject a visual pipeline run."""

    min_lock_iou: float = 0.7
    max_center_error: float = 8.0
    max_id_switches: int = 0
    max_crop_jitter_rms: float = 3.0
    min_body_in_frame_ratio: float = 0.95
    min_pose_coverage: float = 0.85
    min_mean_confidence: float = 0.6
    max_joint_jump: float = 12.0
    min_overlay_frames: int = 1
    min_joint_score: float = 0.3

    def as_dict(self) -> dict[str, float | int]:
        """Return thresholds as a JSON-ready mapping."""
        return asdict(self)


DEFAULT_THRESHOLDS = QaThresholds()
