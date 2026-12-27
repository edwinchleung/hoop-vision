"""Visual QA metrics, PASS/FAIL reports, and synthetic fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from hoop_vision.qa.evaluate import QaReport, evaluate_run
from hoop_vision.qa.fixtures import FRAME_HEIGHT, FRAME_WIDTH, SyntheticRun, bad_run, good_run
from hoop_vision.qa.metrics import (
    body_in_frame_ratio,
    center_error,
    crop_jitter_rms,
    id_switch_count,
    lock_iou,
    max_joint_jump,
    mean_confidence,
    overlay_frame_count,
    pose_coverage,
)
from hoop_vision.qa.thresholds import DEFAULT_THRESHOLDS

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load_fixture(name: str) -> SyntheticRun:
    """Load a labeled synthetic run from tests/fixtures."""
    payload = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    overlay_count = int(payload["overlay_frame_count"])
    height = int(payload["frame_height"])
    width = int(payload["frame_width"])
    overlays = np.zeros((overlay_count, height, width, 3), dtype=np.uint8)
    overlays[:] = (24, 24, 32)
    return SyntheticRun(
        run_id=str(payload["run_id"]),
        pred_boxes=np.asarray(payload["pred_boxes"], dtype=np.float64),
        label_boxes=np.asarray(payload["label_boxes"], dtype=np.float64),
        track_ids=np.asarray(payload["track_ids"], dtype=np.int32),
        crop_boxes=np.asarray(payload["crop_boxes"], dtype=np.float64),
        keypoints=np.asarray(payload["keypoints"], dtype=np.float64),
        scores=np.asarray(payload["scores"], dtype=np.float64),
        overlay_frames=overlays,
        frame_width=width,
        frame_height=height,
    )


def _evaluate(run: SyntheticRun, output_root: Path) -> QaReport:
    """Evaluate a synthetic run and write artifacts under output_root."""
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
    )


def test_lock_iou_is_one_for_identical_boxes() -> None:
    """Identical predicted and labeled boxes score IoU 1."""
    boxes = np.array([[10.0, 10.0, 30.0, 40.0], [12.0, 11.0, 32.0, 41.0]])
    assert lock_iou(boxes, boxes) == 1.0


def test_center_error_is_zero_for_identical_boxes() -> None:
    """Identical boxes have zero mean center error."""
    boxes = np.array([[10.0, 10.0, 30.0, 40.0]])
    assert center_error(boxes, boxes) == 0.0


def test_id_switch_count_detects_track_change() -> None:
    """A track ID change counts as one switch."""
    assert id_switch_count(np.array([1, 1, 2, 2])) == 1
    assert id_switch_count(np.array([7, 7, 7])) == 0


def test_crop_jitter_rms_is_zero_for_static_crops() -> None:
    """A crop that never moves has RMS jitter 0."""
    crops = np.tile(np.array([[10.0, 10.0, 40.0, 80.0]]), (5, 1))
    assert crop_jitter_rms(crops) == 0.0


def test_body_in_frame_ratio_counts_fully_visible_boxes() -> None:
    """Boxes that leave the frame lower the in-frame ratio."""
    boxes = np.array(
        [
            [10.0, 10.0, 40.0, 80.0],
            [-5.0, 10.0, 40.0, 80.0],
        ]
    )
    assert body_in_frame_ratio(boxes, FRAME_WIDTH, FRAME_HEIGHT) == 0.5


def test_pose_coverage_and_mean_confidence() -> None:
    """Coverage is the share of joints above the score cutoff."""
    scores = np.array([[0.9, 0.9, 0.1, 0.8]])
    assert pose_coverage(scores, min_score=0.3) == 0.75
    assert mean_confidence(scores) == float(np.mean(scores))


def test_max_joint_jump_reports_largest_step() -> None:
    """The largest consecutive joint displacement is returned."""
    keypoints = np.zeros((3, 2, 2), dtype=np.float64)
    keypoints[1, 0] = (3.0, 4.0)
    keypoints[2, 0] = (3.0, 4.0)
    assert max_joint_jump(keypoints) == 5.0


def test_overlay_frame_count_matches_stack_length() -> None:
    """Overlay count is the number of saved overlay frames."""
    frames = np.zeros((4, 8, 8, 3), dtype=np.uint8)
    assert overlay_frame_count(frames) == 4


def test_good_fixture_passes(tmp_path: Path) -> None:
    """A stable synthetic lock and pose run passes every threshold."""
    report = _evaluate(_load_fixture("good_run"), tmp_path)
    assert report.passed is True
    assert report.failures == []
    assert report.metrics["lock_iou"] >= DEFAULT_THRESHOLDS.min_lock_iou
    assert report.metrics["id_switch_count"] == 0
    assert report.metrics["overlay_frame_count"] > 0


def test_bad_fixture_fails(tmp_path: Path) -> None:
    """A teleporting box, ID switch, or huge joint jump fails QA."""
    report = _evaluate(_load_fixture("bad_run"), tmp_path)
    assert report.passed is False
    assert report.failures
    assert "id_switch_count" in report.failures or "max_joint_jump" in report.failures


def test_report_json_contains_passed_and_failures(tmp_path: Path) -> None:
    """Each run writes report.json with passed, metrics, thresholds, and failures."""
    run = _load_fixture("bad_run")
    report = _evaluate(run, tmp_path)
    report_path = tmp_path / run.run_id / "report.json"
    sheet_path = tmp_path / run.run_id / "contact_sheet.png"

    assert report_path.is_file()
    assert sheet_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["run_id"] == run.run_id
    assert payload["passed"] is False
    assert payload["passed"] == report.passed
    assert "metrics" in payload
    assert "thresholds" in payload
    assert isinstance(payload["failures"], list)
    assert payload["failures"]
    assert set(payload["metrics"]) >= {
        "lock_iou",
        "center_error",
        "id_switch_count",
        "crop_jitter_rms",
        "body_in_frame_ratio",
        "pose_coverage",
        "mean_confidence",
        "max_joint_jump",
        "overlay_frame_count",
    }


def test_run_qa_script_prints_pass_for_default_good_fixture() -> None:
    """The QA CLI prints PASS when the built-in good fixture meets thresholds."""
    result = subprocess.run(
        [sys.executable, "scripts/run_qa.py"],
        check=False,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "PASS"


def test_builtin_runs_match_json_fixtures() -> None:
    """CLI built-in runs stay aligned with the committed JSON fixtures."""
    loaded_good = _load_fixture("good_run")
    loaded_bad = _load_fixture("bad_run")
    built_good = good_run()
    built_bad = bad_run()
    np.testing.assert_allclose(built_good.pred_boxes, loaded_good.pred_boxes)
    np.testing.assert_allclose(built_bad.pred_boxes, loaded_bad.pred_boxes)
    np.testing.assert_array_equal(built_good.track_ids, loaded_good.track_ids)
    np.testing.assert_array_equal(built_bad.track_ids, loaded_bad.track_ids)
    np.testing.assert_allclose(built_good.keypoints, loaded_good.keypoints)
    np.testing.assert_allclose(built_bad.keypoints, loaded_bad.keypoints)
