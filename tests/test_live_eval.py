"""Optional local live jumpshot eval skip, fixture refusal, and mocked pass."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hoop_vision.harness.live_eval import LiveEvalReport, run_live_eval
from hoop_vision.ingest.detect import BALL_WEIGHTS_NAME, PLAYERS_WEIGHTS_NAME
from hoop_vision.match.library import LIBRARY_INDEX_NAME
from hoop_vision.pose.extract import POSE_WEIGHTS_NAME

TEST_CLIP_NAME = "test-jumpshot.mp4"
ORDERED_PHASES = {"dip": 2, "set": 5, "release": 8}
QUALITY_FLAGS = ("cropped_body",)
MATCH_IDS = {"base_player_id": "curry", "upper_player_id": "booker"}
META_STAMPS = {
    "schema_version": 1,
    "pipeline_version": "0.5.0",
    "run_id": "shot-run-1",
    "git_sha": "abc123",
}


def _isolate_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point live eval at a temporary repo layout with no live-eval assets."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HOOP_MODEL_ROOT", raising=False)
    monkeypatch.delenv("HOOP_DATA_ROOT", raising=False)
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    (tmp_path / "data" / "models").mkdir(parents=True)
    (tmp_path / "data" / "library").mkdir(parents=True)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "catalog").mkdir(parents=True)
    return tmp_path / "artifacts" / "live_eval"


def _write_live_eval_assets(tmp_path: Path) -> None:
    """Create placeholder weights, library index, and test clip under tmp_path."""
    model_root = tmp_path / "data" / "models"
    for name in (PLAYERS_WEIGHTS_NAME, BALL_WEIGHTS_NAME, POSE_WEIGHTS_NAME):
        (model_root / name).write_bytes(b"weights")
    (tmp_path / "data" / "library" / LIBRARY_INDEX_NAME).write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "raw" / TEST_CLIP_NAME).write_bytes(b"clip")


def _load_report(output_root: Path, run_id: str) -> dict[str, object]:
    """Read the live-eval JSON report written for one run."""
    path = output_root / run_id / "report.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _write_shot_record(
    record_dir: Path,
    *,
    phases: dict[str, int] | None = None,
    flags: tuple[str, ...] = QUALITY_FLAGS,
    pose_keys: tuple[str, ...] = ("keypoints_3d", "keypoints_2d", "scores", "timestamps"),
    meta: dict[str, object] | None = None,
) -> None:
    """Write a minimal processed shot record for mocked process_upload."""
    record_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "keypoints_3d": np.zeros((4, 17, 3), dtype=np.float32),
        "keypoints_2d": np.zeros((4, 17, 2), dtype=np.float32),
        "scores": np.ones((4, 17), dtype=np.float32),
        "timestamps": np.arange(4, dtype=np.float32),
    }
    np.savez(record_dir / "pose.npz", **{key: arrays[key] for key in pose_keys})
    shot_payload = {
        "phases": ORDERED_PHASES if phases is None else phases,
        "base_features": {},
        "upper_features": {},
        "match": dict(MATCH_IDS),
    }
    (record_dir / "shot.json").write_text(json.dumps(shot_payload), encoding="utf-8")
    meta_payload = dict(META_STAMPS)
    meta_payload["quality_flags"] = list(flags)
    if meta is not None:
        meta_payload.update(meta)
    (record_dir / "meta.json").write_text(json.dumps(meta_payload), encoding="utf-8")


def _stub_process_upload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    phases: dict[str, int] | None = None,
    flags: tuple[str, ...] = QUALITY_FLAGS,
    pose_keys: tuple[str, ...] = ("keypoints_3d", "keypoints_2d", "scores", "timestamps"),
    meta: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """Replace process_upload with a writer that never loads pose models."""
    calls: list[dict[str, object]] = []
    record_dir = tmp_path / "data" / "processed" / "test-jumpshot" / "shot-run-1"

    def fake_upload(video_bytes: bytes, filename: str, **kwargs: object) -> SimpleNamespace:
        calls.append({"video_bytes": video_bytes, "filename": filename, **kwargs})
        _write_shot_record(
            record_dir,
            phases=phases,
            flags=flags,
            pose_keys=pose_keys,
            meta=meta,
        )
        return SimpleNamespace(
            record=SimpleNamespace(record_dir=record_dir),
            match=SimpleNamespace(
                base_player_id=MATCH_IDS["base_player_id"],
                upper_player_id=MATCH_IDS["upper_player_id"],
            ),
            quality_flags=flags,
            phases=ORDERED_PHASES if phases is None else phases,
        )

    monkeypatch.setattr("hoop_vision.harness.live_eval.process_upload", fake_upload)
    return calls


def _forbid_process_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if live eval tries to process a clip."""

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("process_upload must not run")

    monkeypatch.setattr("hoop_vision.harness.live_eval.process_upload", boom)


def test_missing_clip_skips_and_exits_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing clip writes status skipped and exits 0 without processing."""
    output_root = _isolate_repo(tmp_path, monkeypatch)
    _write_live_eval_assets(tmp_path)
    (tmp_path / "data" / "raw" / TEST_CLIP_NAME).unlink()
    _forbid_process_upload(monkeypatch)

    report = run_live_eval(output_root=output_root)
    payload = _load_report(output_root, report.run_id)

    assert isinstance(report, LiveEvalReport)
    assert report.status == "skipped"
    assert report.exit_code == 0
    assert payload["status"] == "skipped"
    assert payload["passed"] is True


def test_missing_weights_skips_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing detector or pose weights skip live eval with exit 0."""
    output_root = _isolate_repo(tmp_path, monkeypatch)
    _write_live_eval_assets(tmp_path)
    (tmp_path / "data" / "models" / PLAYERS_WEIGHTS_NAME).unlink()
    _forbid_process_upload(monkeypatch)

    report = run_live_eval(output_root=output_root)
    payload = _load_report(output_root, report.run_id)

    assert report.status == "skipped"
    assert report.exit_code == 0
    assert payload["status"] == "skipped"


def test_missing_library_skips_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing library.json skips live eval with exit 0."""
    output_root = _isolate_repo(tmp_path, monkeypatch)
    _write_live_eval_assets(tmp_path)
    (tmp_path / "data" / "library" / LIBRARY_INDEX_NAME).unlink()
    _forbid_process_upload(monkeypatch)

    report = run_live_eval(output_root=output_root)
    payload = _load_report(output_root, report.run_id)

    assert report.status == "skipped"
    assert report.exit_code == 0
    assert payload["status"] == "skipped"


def test_fixture_mode_refuses_live_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """HOOP_UI_FIXTURE=1 fails live eval instead of silently using fixtures."""
    output_root = _isolate_repo(tmp_path, monkeypatch)
    _write_live_eval_assets(tmp_path)
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    _forbid_process_upload(monkeypatch)

    report = run_live_eval(output_root=output_root)
    payload = _load_report(output_root, report.run_id)

    assert report.passed is False
    assert report.status == "failed"
    assert report.exit_code != 0
    assert payload["passed"] is False
    assert payload["status"] == "failed"
    joined = " ".join(str(item) for item in payload["failures"]).lower()
    assert "fixture" in joined


def test_mocked_upload_with_ordered_phases_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mocked live upload with dip < set < release writes a passed report."""
    output_root = _isolate_repo(tmp_path, monkeypatch)
    _write_live_eval_assets(tmp_path)
    calls = _stub_process_upload(monkeypatch, tmp_path)

    report = run_live_eval(output_root=output_root)
    payload = _load_report(output_root, report.run_id)

    assert report.passed is True
    assert report.status == "passed"
    assert report.exit_code == 0
    assert payload["passed"] is True
    assert payload["status"] == "passed"
    assert payload["phases"] == ORDERED_PHASES
    assert payload["flags"] == list(QUALITY_FLAGS)
    assert payload["match_ids"] == MATCH_IDS
    assert payload["failures"] == []
    assert len(calls) == 1
    assert calls[0]["filename"] == TEST_CLIP_NAME
    assert calls[0]["source_type"] == "phone"
    assert calls[0]["shooting_side"] == "right"
    assert calls[0]["video_bytes"] == b"clip"
