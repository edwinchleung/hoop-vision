"""Evaluate a visual pipeline run against QA thresholds."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hoop_vision.qa.fixtures import SyntheticRun
from hoop_vision.qa.metrics import (
    body_in_frame_ratio,
    center_error,
    crop_jitter_rms,
    id_switch_count,
    identity_consistency,
    lock_iou,
    max_joint_jump,
    mean_confidence,
    overlay_frame_count,
    pose_coverage,
)
from hoop_vision.qa.report import QaReport, write_contact_sheet, write_report
from hoop_vision.qa.thresholds import DEFAULT_THRESHOLDS, QaThresholds

DEFAULT_OUTPUT_ROOT = Path("artifacts/qa")


def evaluate_run(
    run_id: str,
    pred_boxes: np.ndarray,
    label_boxes: np.ndarray,
    track_ids: np.ndarray,
    crop_boxes: np.ndarray,
    keypoints: np.ndarray,
    scores: np.ndarray,
    overlay_frames: np.ndarray,
    frame_width: int,
    frame_height: int,
    output_root: Path | None = None,
    thresholds: QaThresholds | None = None,
) -> QaReport:
    """Compute visual metrics, write artifacts, and return a PASS/FAIL report."""
    limits = thresholds if thresholds is not None else DEFAULT_THRESHOLDS
    metrics = {
        "lock_iou": lock_iou(pred_boxes, label_boxes),
        "identity_consistency": identity_consistency(pred_boxes, label_boxes),
        "center_error": center_error(pred_boxes, label_boxes),
        "id_switch_count": float(id_switch_count(track_ids)),
        "crop_jitter_rms": crop_jitter_rms(crop_boxes),
        "body_in_frame_ratio": body_in_frame_ratio(pred_boxes, frame_width, frame_height),
        "pose_coverage": pose_coverage(scores, min_score=limits.min_joint_score),
        "mean_confidence": mean_confidence(scores),
        "max_joint_jump": max_joint_jump(keypoints),
        "overlay_frame_count": float(overlay_frame_count(overlay_frames)),
    }
    failures = _failed_metrics(metrics, limits)
    report = QaReport(
        run_id=run_id,
        passed=not failures,
        metrics=metrics,
        thresholds=limits.as_dict(),
        failures=failures,
    )
    root = DEFAULT_OUTPUT_ROOT if output_root is None else Path(output_root)
    run_dir = root / run_id
    write_report(report, run_dir)
    write_contact_sheet(overlay_frames, pred_boxes, run_dir)
    return report


def evaluate_synthetic_run(
    run: SyntheticRun,
    output_root: Path | None = None,
    thresholds: QaThresholds | None = None,
) -> QaReport:
    """Evaluate one built-in synthetic run and write its QA artifacts."""
    return evaluate_run(
        run_id=run.run_id,
        pred_boxes=run.pred_boxes,
        label_boxes=run.label_boxes,
        track_ids=run.track_ids,
        crop_boxes=run.crop_boxes,
        keypoints=run.keypoints,
        scores=run.scores,
        overlay_frames=run.overlay_frames,
        frame_width=run.frame_width,
        frame_height=run.frame_height,
        output_root=output_root,
        thresholds=thresholds,
    )


def _failed_metrics(metrics: dict[str, float], limits: QaThresholds) -> list[str]:
    """Return metric names that miss their threshold."""
    checks = (
        ("lock_iou", metrics["lock_iou"] < limits.min_lock_iou),
        ("center_error", metrics["center_error"] > limits.max_center_error),
        ("id_switch_count", metrics["id_switch_count"] > limits.max_id_switches),
        ("crop_jitter_rms", metrics["crop_jitter_rms"] > limits.max_crop_jitter_rms),
        (
            "body_in_frame_ratio",
            metrics["body_in_frame_ratio"] < limits.min_body_in_frame_ratio,
        ),
        ("pose_coverage", metrics["pose_coverage"] < limits.min_pose_coverage),
        ("mean_confidence", metrics["mean_confidence"] < limits.min_mean_confidence),
        ("max_joint_jump", metrics["max_joint_jump"] > limits.max_joint_jump),
        (
            "overlay_frame_count",
            metrics["overlay_frame_count"] < limits.min_overlay_frames,
        ),
    )
    return [name for name, failed in checks if failed]
