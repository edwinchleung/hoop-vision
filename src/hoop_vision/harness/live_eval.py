"""Run optional local live jumpshot eval and write a JSON report."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from hoop_vision.app.pipeline import fixture_mode, process_upload
from hoop_vision.data.paths import resolve_data_roots, resolve_library_root
from hoop_vision.data.schema import POSE_KEYS
from hoop_vision.ingest.detect import (
    BALL_WEIGHTS_NAME,
    PLAYERS_WEIGHTS_NAME,
    resolve_model_root,
)
from hoop_vision.match.library import LIBRARY_INDEX_NAME
from hoop_vision.pose.extract import pose_weights_path
from hoop_vision.versioning import new_run_id

LiveEvalStatus = Literal["passed", "failed", "skipped"]
DEFAULT_OUTPUT_ROOT = Path("artifacts/live_eval")
DEFAULT_DATA_ROOT = Path("data")
TEST_CLIP_NAME = "test-jumpshot.mp4"
DEFAULT_SOURCE_TYPE = "phone"
DEFAULT_SHOOTING_SIDE = "right"
REQUIRED_META_STAMPS = ("schema_version", "pipeline_version", "run_id", "git_sha")
REPORT_NAME = "report.json"
FIXTURE_REFUSAL = "HOOP_UI_FIXTURE=1; live eval must not use fixtures"


@dataclass(frozen=True, slots=True)
class LiveEvalReport:
    """Live-eval verdict plus phases, flags, match ids, and failures."""

    run_id: str
    passed: bool
    status: LiveEvalStatus
    phases: dict[str, int]
    flags: tuple[str, ...]
    match_ids: dict[str, str]
    failures: tuple[str, ...]
    report_path: Path

    @property
    def exit_code(self) -> int:
        """Return 0 when live eval passed or was skipped."""
        return 0 if self.passed else 1


def default_clip_path() -> Path:
    """Return the live-eval jumpshot path under HOOP_DATA_ROOT or data/raw."""
    env_root = os.environ.get("HOOP_DATA_ROOT", "").strip()
    root = Path(env_root) if env_root else DEFAULT_DATA_ROOT
    return root / "raw" / TEST_CLIP_NAME


def run_live_eval(
    *,
    output_root: Path | None = None,
    clip_path: Path | None = None,
) -> LiveEvalReport:
    """Process the default clip when assets exist, otherwise skip or fail."""
    destination = DEFAULT_OUTPUT_ROOT if output_root is None else output_root
    run_id = new_run_id()
    resolved_clip = default_clip_path() if clip_path is None else clip_path
    missing = _missing_assets(resolved_clip)
    if missing:
        return _finish(
            destination,
            run_id=run_id,
            status="skipped",
            failures=tuple(missing),
        )
    if fixture_mode():
        return _finish(
            destination,
            run_id=run_id,
            status="failed",
            failures=(FIXTURE_REFUSAL,),
        )
    return _evaluate_clip(destination, run_id=run_id, clip_path=resolved_clip)


def format_summary(report: LiveEvalReport) -> str:
    """Return a short human summary of the live-eval verdict and report path."""
    lines = [
        f"passed: {str(report.passed).lower()}",
        f"status: {report.status}",
    ]
    for failure in report.failures:
        lines.append(f"failure: {failure}")
    lines.append(f"report: {report.report_path}")
    return "\n".join(lines)


def _missing_assets(clip_path: Path) -> list[str]:
    model_root = resolve_model_root()
    required = (
        clip_path,
        model_root / PLAYERS_WEIGHTS_NAME,
        model_root / BALL_WEIGHTS_NAME,
        pose_weights_path(model_root),
        resolve_library_root() / LIBRARY_INDEX_NAME,
    )
    return [f"{path} not found" for path in required if not path.is_file()]


def _evaluate_clip(destination: Path, *, run_id: str, clip_path: Path) -> LiveEvalReport:
    processed_root, catalog_path = resolve_data_roots()
    try:
        result = process_upload(
            clip_path.read_bytes(),
            clip_path.name,
            processed_root=processed_root,
            catalog_path=catalog_path,
            source_type=DEFAULT_SOURCE_TYPE,
            shooting_side=DEFAULT_SHOOTING_SIDE,
        )
    except Exception as exc:
        return _finish(
            destination,
            run_id=run_id,
            status="failed",
            failures=(f"processing failed: {exc}",),
        )
    phases, flags, match_ids, failures = _inspect_record(Path(result.record.record_dir))
    status: LiveEvalStatus = "failed" if failures else "passed"
    return _finish(
        destination,
        run_id=run_id,
        status=status,
        phases=phases,
        flags=flags,
        match_ids=match_ids,
        failures=tuple(failures),
    )


def _inspect_record(
    record_dir: Path,
) -> tuple[dict[str, int], tuple[str, ...], dict[str, str], list[str]]:
    failures: list[str] = []
    pose_failures = _pose_failures(record_dir / "pose.npz")
    failures.extend(pose_failures)
    shot_payload, shot_error = _read_json(record_dir / "shot.json")
    if shot_error:
        failures.append(shot_error)
        phases: dict[str, int] = {}
        match_ids: dict[str, str] = {}
    else:
        phases, phase_failures = _ordered_phases(shot_payload.get("phases"))
        failures.extend(phase_failures)
        match_ids = _match_ids(shot_payload.get("match"))
    meta_payload, meta_error = _read_json(record_dir / "meta.json")
    if meta_error:
        failures.append(meta_error)
        flags: tuple[str, ...] = ()
    else:
        failures.extend(_meta_stamp_failures(meta_payload))
        flags = _quality_flags(meta_payload.get("quality_flags"))
    return phases, flags, match_ids, failures


def _pose_failures(pose_path: Path) -> list[str]:
    if not pose_path.is_file():
        return [f"{pose_path} not found"]
    try:
        with np.load(pose_path) as payload:
            missing = [key for key in POSE_KEYS if key not in payload.files]
    except (OSError, ValueError) as exc:
        return [f"pose.npz unreadable: {exc}"]
    if missing:
        return [f"pose.npz missing {', '.join(missing)}"]
    return []


def _read_json(path: Path) -> tuple[dict[str, object], str | None]:
    if not path.is_file():
        return {}, f"{path} not found"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"{path.name} unreadable: {exc}"
    if not isinstance(payload, dict):
        return {}, f"{path.name} must be an object"
    return payload, None


def _ordered_phases(raw: object) -> tuple[dict[str, int], list[str]]:
    if not isinstance(raw, dict):
        return {}, ["shot.json phases missing"]
    try:
        phases = {key: int(raw[key]) for key in ("dip", "set", "release")}
    except (KeyError, TypeError, ValueError):
        return {}, ["shot.json phases missing dip, set, or release"]
    if not (phases["dip"] < phases["set"] < phases["release"]):
        return phases, ["phases must satisfy dip < set < release"]
    return phases, []


def _match_ids(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    match_ids: dict[str, str] = {}
    for key in ("base_player_id", "upper_player_id"):
        value = raw.get(key)
        if value is not None:
            match_ids[key] = str(value)
    return match_ids


def _meta_stamp_failures(payload: dict[str, object]) -> list[str]:
    missing = [
        key for key in REQUIRED_META_STAMPS if key not in payload or payload[key] in (None, "")
    ]
    if missing:
        return [f"meta.json missing {', '.join(missing)}"]
    return []


def _quality_flags(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(str(item) for item in raw)


def _finish(
    output_root: Path,
    *,
    run_id: str,
    status: LiveEvalStatus,
    phases: dict[str, int] | None = None,
    flags: tuple[str, ...] = (),
    match_ids: dict[str, str] | None = None,
    failures: tuple[str, ...] = (),
) -> LiveEvalReport:
    passed = status != "failed"
    report_path = _write_report(
        output_root / run_id,
        run_id=run_id,
        passed=passed,
        status=status,
        phases={} if phases is None else phases,
        flags=flags,
        match_ids={} if match_ids is None else match_ids,
        failures=failures,
    )
    return LiveEvalReport(
        run_id=run_id,
        passed=passed,
        status=status,
        phases={} if phases is None else phases,
        flags=flags,
        match_ids={} if match_ids is None else match_ids,
        failures=failures,
        report_path=report_path,
    )


def _write_report(
    run_dir: Path,
    *,
    run_id: str,
    passed: bool,
    status: LiveEvalStatus,
    phases: dict[str, int],
    flags: tuple[str, ...],
    match_ids: dict[str, str],
    failures: tuple[str, ...],
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / REPORT_NAME
    payload = {
        "run_id": run_id,
        "passed": passed,
        "status": status,
        "phases": phases,
        "flags": list(flags),
        "match_ids": match_ids,
        "failures": list(failures),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
