"""Run CI-parity gates and write a verify report."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hoop_vision.harness.doctor import run_doctor
from hoop_vision.versioning import new_run_id

GateStatus = Literal["passed", "failed", "skipped"]
DEFAULT_OUTPUT_ROOT = Path("artifacts/verify")
REPORT_NAME = "report.json"
LIVE_EVAL_SCRIPT = Path("scripts") / "run_live_eval.py"
WEB_DIR_NAME = "web"
FAILURE_TAIL_LINES = 20


@dataclass(frozen=True, slots=True)
class VerifyGate:
    """One verify gate with passed, failed, or skipped status."""

    name: str
    status: GateStatus
    detail: str
    command: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VerifyReport:
    """Overall verify verdict plus per-gate results."""

    run_id: str
    passed: bool
    gates: tuple[VerifyGate, ...]
    report_path: Path

    @property
    def exit_code(self) -> int:
        """Return 0 when every required gate passed or was skipped."""
        return 0 if self.passed else 1


def run_verify(
    *,
    output_root: Path | None = None,
    repo_root: Path | None = None,
    skip_e2e: bool = False,
    live: bool = False,
    docker: bool = False,
) -> VerifyReport:
    """Run required gates, write report.json, and return the report."""
    root = Path.cwd() if repo_root is None else repo_root
    destination = DEFAULT_OUTPUT_ROOT if output_root is None else output_root
    run_id = new_run_id()
    gates = [
        *_cpu_gates(root, skip_e2e=skip_e2e),
        *_optional_gates(root, live=live, docker=docker),
    ]
    passed = all(gate.status != "failed" for gate in gates)
    report_path = _write_report(destination / run_id, run_id=run_id, passed=passed, gates=gates)
    return VerifyReport(
        run_id=run_id,
        passed=passed,
        gates=tuple(gates),
        report_path=report_path,
    )


def format_summary(report: VerifyReport) -> str:
    """Return a short human summary of verify gates and the report path."""
    lines = [f"passed: {str(report.passed).lower()}"]
    for gate in report.gates:
        lines.append(f"{gate.status:7} {gate.name}: {gate.detail}")
    lines.append(f"report: {report.report_path}")
    return "\n".join(lines)


def _cpu_gates(repo_root: Path, *, skip_e2e: bool) -> list[VerifyGate]:
    uv = _tool("uv")
    pnpm = _tool("pnpm")
    web_root = repo_root / WEB_DIR_NAME
    gates = [
        _run_gate("ruff_check", [uv, "run", "ruff", "check", "."], cwd=repo_root),
        _run_gate("ruff_format", [uv, "run", "ruff", "format", "--check", "."], cwd=repo_root),
        _run_gate("pytest", [uv, "run", "pytest"], cwd=repo_root),
        _run_gate(
            "synthetic_qa",
            [uv, "run", "python", "scripts/run_qa.py"],
            cwd=repo_root,
        ),
        _run_gate("web_test", [pnpm, "test"], cwd=web_root),
        _run_gate("web_typecheck", [pnpm, "typecheck"], cwd=web_root),
        _run_gate("web_lint", [pnpm, "lint"], cwd=web_root),
        _run_gate("web_build", [pnpm, "build"], cwd=web_root),
    ]
    if skip_e2e:
        gates.append(VerifyGate("playwright", "skipped", "--skip-e2e"))
    else:
        gates.append(_run_gate("playwright", [pnpm, "exec", "playwright", "test"], cwd=web_root))
    return gates


def _optional_gates(repo_root: Path, *, live: bool, docker: bool) -> list[VerifyGate]:
    gates: list[VerifyGate] = []
    if live:
        gates.append(_live_gate(repo_root))
    if docker:
        gates.append(
            _run_gate(
                "docker_test",
                [_tool("docker"), "compose", "-f", "compose.test.yml", "run", "--rm", "test"],
                cwd=repo_root,
            )
        )
    return gates


def _live_gate(repo_root: Path) -> VerifyGate:
    doctor = run_doctor(repo_root=repo_root)
    if not doctor.live_eval_ready:
        return VerifyGate("live_eval", "skipped", "doctor live_eval_ready is false")
    script = repo_root / LIVE_EVAL_SCRIPT
    if not script.is_file():
        return VerifyGate("live_eval", "skipped", f"{LIVE_EVAL_SCRIPT.as_posix()} is missing")
    return _run_gate(
        "live_eval",
        [_tool("uv"), "run", "python", LIVE_EVAL_SCRIPT.as_posix()],
        cwd=repo_root,
    )


def _run_gate(name: str, command: list[str], *, cwd: Path) -> VerifyGate:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, UnicodeError) as exc:
        return VerifyGate(name, "failed", str(exc), tuple(command))
    if completed.returncode == 0:
        return VerifyGate(name, "passed", "exit 0", tuple(command))
    return VerifyGate(
        name,
        "failed",
        _failure_detail(completed.stdout, completed.stderr, completed.returncode),
        tuple(command),
    )


def _failure_detail(stdout: str | None, stderr: str | None, returncode: int) -> str:
    """Return a short combined stdout/stderr tail for a failed gate."""
    parts = [part.strip() for part in (stdout, stderr) if part and part.strip()]
    combined = "\n".join(parts)
    if not combined:
        return f"exit {returncode}"
    return "\n".join(combined.splitlines()[-FAILURE_TAIL_LINES:])


def _tool(name: str) -> str:
    found = shutil.which(name)
    return found if found is not None else name


def _write_report(
    run_dir: Path,
    *,
    run_id: str,
    passed: bool,
    gates: list[VerifyGate],
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / REPORT_NAME
    payload = {
        "run_id": run_id,
        "passed": passed,
        "gates": [
            {
                "name": gate.name,
                "status": gate.status,
                "detail": gate.detail,
                "command": list(gate.command),
            }
            for gate in gates
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
