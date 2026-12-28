"""Check local tools and live-eval assets for the agent harness."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hoop_vision.app.pipeline import fixture_mode
from hoop_vision.data.paths import resolve_library_root
from hoop_vision.ingest.detect import (
    BALL_WEIGHTS_NAME,
    PLAYERS_WEIGHTS_NAME,
    resolve_model_root,
)
from hoop_vision.match.library import LIBRARY_INDEX_NAME
from hoop_vision.pose.extract import POSE_WEIGHTS_NAME, pose_weights_path
from hoop_vision.versioning import new_run_id

CheckStatus = Literal["ok", "warn", "missing"]
DEFAULT_OUTPUT_ROOT = Path("artifacts/doctor")
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_PYTHON_VERSION = "3.13"
DEFAULT_NODE_MAJOR = 24
DEFAULT_HOOP_PORT = 8501
TEST_CLIP_NAME = "test-jumpshot.mp4"
WATCHED_PORTS = (3000, 8000, 8501)
REPORT_NAME = "report.json"


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    """One environment check with ok, warn, or missing status."""

    name: str
    status: CheckStatus
    detail: str


@dataclass(frozen=True, slots=True)
class DoctorReport:
    """CPU and live-eval readiness plus per-check results."""

    run_id: str
    cpu_ready: bool
    live_eval_ready: bool
    checks: tuple[DoctorCheck, ...]
    report_path: Path


def _resolve_data_root() -> Path:
    """Return HOOP_DATA_ROOT when set, otherwise the package data default."""
    env_root = os.environ.get("HOOP_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return DEFAULT_DATA_ROOT


def _test_clip_path() -> Path:
    """Return the live-eval jumpshot path under the data root."""
    return _resolve_data_root() / "raw" / TEST_CLIP_NAME


def run_doctor(
    *,
    output_root: Path | None = None,
    repo_root: Path | None = None,
) -> DoctorReport:
    """Run environment checks, write report.json, and return the report."""
    root = Path.cwd() if repo_root is None else repo_root
    destination = DEFAULT_OUTPUT_ROOT if output_root is None else output_root
    run_id = new_run_id()
    checks = tuple(_collect_checks(root))
    cpu_ready = _cpu_ready(checks)
    live_eval_ready = _live_eval_ready()
    report_path = _write_report(
        destination / run_id,
        run_id=run_id,
        cpu_ready=cpu_ready,
        live_eval_ready=live_eval_ready,
        checks=checks,
    )
    return DoctorReport(
        run_id=run_id,
        cpu_ready=cpu_ready,
        live_eval_ready=live_eval_ready,
        checks=checks,
        report_path=report_path,
    )


def format_summary(report: DoctorReport) -> str:
    """Return a short human summary of doctor readiness and checks."""
    lines = [
        f"cpu_ready: {str(report.cpu_ready).lower()}",
        f"live_eval_ready: {str(report.live_eval_ready).lower()}",
    ]
    for check in report.checks:
        lines.append(f"{check.status:7} {check.name}: {check.detail}")
    lines.append(f"report: {report.report_path}")
    return "\n".join(lines)


def _collect_checks(repo_root: Path) -> list[DoctorCheck]:
    checks = [
        _tool_check("uv"),
        _python_check(repo_root),
        _tool_check("pnpm"),
        _node_check(),
        *_weight_checks(),
        _file_check("library", resolve_library_root() / LIBRARY_INDEX_NAME),
        _file_check("test_clip", _test_clip_path()),
        _fixture_check(),
        _docker_check(),
        _compose_health_check(),
        *_port_checks(),
    ]
    return checks


def _cpu_ready(checks: tuple[DoctorCheck, ...]) -> bool:
    present = {check.name: check.status != "missing" for check in checks}
    return present.get("uv", False) and present.get("node", False) and present.get("pnpm", False)


def _live_eval_ready() -> bool:
    model_root = resolve_model_root()
    weights = (
        model_root / PLAYERS_WEIGHTS_NAME,
        model_root / BALL_WEIGHTS_NAME,
        pose_weights_path(model_root),
    )
    assets_present = (
        all(path.is_file() for path in weights)
        and (resolve_library_root() / LIBRARY_INDEX_NAME).is_file()
        and _test_clip_path().is_file()
    )
    return assets_present and not fixture_mode()


def _tool_check(name: str) -> DoctorCheck:
    path = shutil.which(name)
    if path is None:
        return DoctorCheck(name, "missing", f"{name} not found on PATH")
    version = _command_output([path, "--version"])
    detail = version.splitlines()[0] if version else path
    return DoctorCheck(name, "ok", detail)


def _python_check(repo_root: Path) -> DoctorCheck:
    required = _required_python(repo_root)
    current = f"{sys.version_info.major}.{sys.version_info.minor}"
    if current == required:
        return DoctorCheck("python", "ok", f"{current} matches .python-version")
    return DoctorCheck("python", "warn", f"{current} (expected {required})")


def _required_python(repo_root: Path) -> str:
    version_file = repo_root / ".python-version"
    if version_file.is_file():
        text = version_file.read_text(encoding="utf-8").strip()
        if text:
            return text.splitlines()[0].strip()
    return DEFAULT_PYTHON_VERSION


def _node_check() -> DoctorCheck:
    path = shutil.which("node")
    if path is None:
        return DoctorCheck("node", "missing", "node not found on PATH")
    version = _command_output([path, "--version"]) or ""
    major = _node_major(version)
    if major == DEFAULT_NODE_MAJOR:
        return DoctorCheck("node", "ok", version or path)
    detail = version or path
    return DoctorCheck("node", "warn", f"{detail} (expected Node {DEFAULT_NODE_MAJOR})")


def _node_major(version: str) -> int | None:
    text = version.strip().lstrip("vV")
    if not text:
        return None
    head = text.split(".", 1)[0]
    if not head.isdigit():
        return None
    return int(head)


def _weight_checks() -> list[DoctorCheck]:
    model_root = resolve_model_root()
    return [
        _file_check(PLAYERS_WEIGHTS_NAME, model_root / PLAYERS_WEIGHTS_NAME),
        _file_check(BALL_WEIGHTS_NAME, model_root / BALL_WEIGHTS_NAME),
        _file_check(POSE_WEIGHTS_NAME, pose_weights_path(model_root)),
    ]


def _file_check(name: str, path: Path) -> DoctorCheck:
    if path.is_file():
        return DoctorCheck(name, "ok", str(path))
    return DoctorCheck(name, "missing", f"{path} not found")


def _fixture_check() -> DoctorCheck:
    raw = os.environ.get("HOOP_UI_FIXTURE", "")
    enabled = fixture_mode()
    effective = "1" if enabled else "off"
    detail = f"effective={effective} raw={raw!r}"
    if enabled:
        return DoctorCheck("fixture", "warn", detail)
    return DoctorCheck("fixture", "ok", detail)


def _docker_check() -> DoctorCheck:
    path = shutil.which("docker")
    if path is None:
        return DoctorCheck("docker", "missing", "docker not found on PATH")
    version = _command_output([path, "--version"])
    detail = version.splitlines()[0] if version else path
    return DoctorCheck("docker", "ok", detail)


def _compose_health_check() -> DoctorCheck:
    port = _hoop_port()
    url = f"http://127.0.0.1:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=1.5) as response:
            body = response.read().decode("utf-8", errors="replace").strip()
            if response.status == 200 and body == "ok":
                return DoctorCheck("compose_web", "ok", f"{url} healthy")
            return DoctorCheck("compose_web", "warn", f"{url} status={response.status}")
    except (urllib.error.URLError, TimeoutError, OSError):
        return DoctorCheck("compose_web", "warn", f"stack not healthy at {url}")


def _hoop_port() -> int:
    raw = os.environ.get("HOOP_PORT", "").strip()
    if raw.isdigit():
        return int(raw)
    return DEFAULT_HOOP_PORT


def _port_checks() -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    for port in WATCHED_PORTS:
        name = f"port_{port}"
        if _port_occupied(port):
            checks.append(DoctorCheck(name, "warn", f"{port} is occupied"))
        else:
            checks.append(DoctorCheck(name, "ok", f"{port} is free"))
    return checks


def _port_occupied(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _command_output(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    output = (completed.stdout or completed.stderr).strip()
    return output or None


def _write_report(
    run_dir: Path,
    *,
    run_id: str,
    cpu_ready: bool,
    live_eval_ready: bool,
    checks: tuple[DoctorCheck, ...],
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / REPORT_NAME
    payload = {
        "run_id": run_id,
        "cpu_ready": cpu_ready,
        "live_eval_ready": live_eval_ready,
        "checks": [
            {"name": check.name, "status": check.status, "detail": check.detail} for check in checks
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
