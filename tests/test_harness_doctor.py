"""Environment doctor checks for CPU verify and live-eval readiness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hoop_vision.harness.doctor import run_doctor
from hoop_vision.ingest.detect import BALL_WEIGHTS_NAME, PLAYERS_WEIGHTS_NAME
from hoop_vision.match.library import LIBRARY_INDEX_NAME
from hoop_vision.pose.extract import POSE_WEIGHTS_NAME

TEST_CLIP_NAME = "test-jumpshot.mp4"


def _isolate_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point doctor at a temporary repo layout with no live-eval assets."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HOOP_MODEL_ROOT", raising=False)
    monkeypatch.delenv("HOOP_DATA_ROOT", raising=False)
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    monkeypatch.delenv("HOOP_PORT", raising=False)
    (tmp_path / ".python-version").write_text("3.13\n", encoding="utf-8")
    (tmp_path / "data" / "models").mkdir(parents=True)
    (tmp_path / "data" / "library").mkdir(parents=True)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    return tmp_path / "artifacts" / "doctor"


def _write_live_eval_assets(tmp_path: Path) -> None:
    """Create placeholder weights, library index, and test clip under tmp_path."""
    model_root = tmp_path / "data" / "models"
    for name in (PLAYERS_WEIGHTS_NAME, BALL_WEIGHTS_NAME, POSE_WEIGHTS_NAME):
        (model_root / name).write_bytes(b"weights")
    (tmp_path / "data" / "library" / LIBRARY_INDEX_NAME).write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "raw" / TEST_CLIP_NAME).write_bytes(b"clip")


def _load_report(output_root: Path, run_id: str) -> dict[str, object]:
    """Read the doctor JSON report written for one run."""
    path = output_root / run_id / "report.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_missing_weights_keeps_cpu_ready_and_blocks_live_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing live-eval assets leave CPU verify ready and live eval unready."""
    output_root = _isolate_repo(tmp_path, monkeypatch)
    report = run_doctor(output_root=output_root)
    payload = _load_report(output_root, report.run_id)

    assert report.cpu_ready is True
    assert report.live_eval_ready is False
    assert payload["cpu_ready"] is True
    assert payload["live_eval_ready"] is False
    assert payload["run_id"] == report.run_id


def test_live_eval_ready_when_assets_exist_and_fixture_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Weights, library, and clip with fixture off mark live eval ready."""
    output_root = _isolate_repo(tmp_path, monkeypatch)
    _write_live_eval_assets(tmp_path)
    report = run_doctor(output_root=output_root)
    payload = _load_report(output_root, report.run_id)

    assert report.live_eval_ready is True
    assert payload["live_eval_ready"] is True


def test_fixture_mode_blocks_live_eval_even_when_assets_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HOOP_UI_FIXTURE=1 keeps live eval unready even when assets exist."""
    output_root = _isolate_repo(tmp_path, monkeypatch)
    _write_live_eval_assets(tmp_path)
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    report = run_doctor(output_root=output_root)
    payload = _load_report(output_root, report.run_id)

    assert report.live_eval_ready is False
    assert payload["live_eval_ready"] is False
