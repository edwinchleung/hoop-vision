"""Base and Upper motion features from a cataloged pose sequence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hoop_vision.data.schema import ShotFeatures, ShotRecord
from hoop_vision.shot.phases import detect_shot_phases, joint_angle_degrees, shooting_joints

RESAMPLE_COUNT = 32
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


def analyze_shot(record: ShotRecord, shooting_side: str = "right") -> ShotFeatures:
    """Compute phases plus Base and Upper motion features for one shot record."""
    keypoints_2d = _analysis_joints_2d(record)
    phases = detect_shot_phases(keypoints_2d, shooting_side=shooting_side)
    dip = int(phases["dip"])
    set_frame = int(phases["set"])
    release = int(phases["release"])
    side = shooting_joints(shooting_side)
    scale = _body_scale(keypoints_2d, dip, release)
    return ShotFeatures(
        phases=phases,
        base_features=_base_features(keypoints_2d, side, dip, set_frame, release, scale),
        upper_features=_upper_features(keypoints_2d, side, dip, set_frame, release, scale),
        match={},
    )


def write_shot_features(record_dir: Path, features: ShotFeatures) -> None:
    """Update shot.json in the current run directory only."""
    run_dir = Path(record_dir)
    shot_path = run_dir / "shot.json"
    if not shot_path.is_file():
        raise FileNotFoundError(shot_path)
    shot_path.write_text(json.dumps(features.as_dict(), indent=2) + "\n", encoding="utf-8")


def _resample_curve(values: np.ndarray, sample_count: int = RESAMPLE_COUNT) -> list[float]:
    """Linearly resample a 1D series onto ``sample_count`` points."""
    series = np.asarray(values, dtype=np.float64)
    if series.ndim != 1 or series.shape[0] == 0:
        raise ValueError("curve must be a non-empty 1D series")
    if series.shape[0] == 1:
        return [float(series[0])] * sample_count
    source = np.linspace(0.0, 1.0, series.shape[0])
    target = np.linspace(0.0, 1.0, sample_count)
    return [float(value) for value in np.interp(target, source, series)]


def _analysis_joints_2d(record: ShotRecord) -> np.ndarray:
    if record.keypoints_2d_smooth is not None:
        return np.asarray(record.keypoints_2d_smooth, dtype=np.float64)
    return np.asarray(record.keypoints_2d, dtype=np.float64)


def _body_scale(keypoints_2d: np.ndarray, dip: int, release: int) -> float:
    widths = _shoulder_widths(keypoints_2d[dip : release + 1])
    scale = float(np.mean(widths))
    if scale <= 0.0:
        raise ValueError("shoulder width scale must be positive")
    return scale


def _shoulder_widths(window: np.ndarray) -> np.ndarray:
    delta = window[:, LEFT_SHOULDER] - window[:, RIGHT_SHOULDER]
    return np.linalg.norm(delta, axis=1)


def _ankle_distances(window: np.ndarray) -> np.ndarray:
    delta = window[:, LEFT_ANKLE] - window[:, RIGHT_ANKLE]
    return np.linalg.norm(delta, axis=1)


def _base_features(
    keypoints_2d: np.ndarray,
    side: dict[str, int],
    dip: int,
    set_frame: int,
    release: int,
    scale: float,
) -> dict[str, object]:
    window = keypoints_2d[dip : release + 1]
    knee_angles = np.array(
        [
            joint_angle_degrees(frame[side["hip"]], frame[side["knee"]], frame[side["ankle"]])
            for frame in window
        ],
        dtype=np.float64,
    )
    hip_heights = -keypoints_2d[:, side["hip"], 1]
    hip_drop = float((hip_heights[set_frame] - hip_heights[dip]) / scale)
    mean_ankle = float(np.mean(_ankle_distances(window)))
    mean_shoulder = float(np.mean(_shoulder_widths(window)))
    stance_width = mean_ankle / scale
    feet_minus_shoulders = (mean_ankle - mean_shoulder) / scale
    return {
        "knee_flexion_curve": _resample_curve(knee_angles),
        "hip_drop": hip_drop,
        "stance_width": float(stance_width),
        "feet_vs_shoulders": float(feet_minus_shoulders),
        "feet_minus_shoulders": float(feet_minus_shoulders),
    }


def _upper_features(
    keypoints_2d: np.ndarray,
    side: dict[str, int],
    dip: int,
    set_frame: int,
    release: int,
    scale: float,
) -> dict[str, object]:
    release_window = keypoints_2d[set_frame : release + 1]
    elbow_offsets = np.abs(
        release_window[:, side["elbow"], 0] - release_window[:, side["shoulder"], 0]
    )
    wrist_height = -keypoints_2d[set_frame, side["wrist"], 1]
    shoulder_height = -keypoints_2d[set_frame, side["shoulder"], 1]
    wrist_path = -keypoints_2d[dip : release + 1, side["wrist"], 1] / scale
    return {
        "elbow_flare": float(np.mean(elbow_offsets) / scale),
        "set_point_height": float((wrist_height - shoulder_height) / scale),
        "release_angle": joint_angle_degrees(
            keypoints_2d[release, side["shoulder"]],
            keypoints_2d[release, side["elbow"]],
            keypoints_2d[release, side["wrist"]],
        ),
        "wrist_path_timing": _resample_curve(wrist_path),
    }
