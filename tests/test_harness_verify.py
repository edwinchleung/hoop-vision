"""One-command verify gates, flags, and JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hoop_vision.harness.verify import VerifyReport, run_verify

DEFAULT_GATE_NAMES = (
    "ruff_check",
    "ruff_format",
    "pytest",
    "synthetic_qa",
    "web_test",
    "web_typecheck",
    "web_lint",
    "web_build",
    "playwright",
)


def _load_report(output_root: Path, run_id: str) -> dict[str, object]:
    """Read the verify JSON report written for one run."""
    path = output_root / run_id / "report.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _gate_status(report: VerifyReport, name: str) -> str:
    """Return the status of one named verify gate."""
    for gate in report.gates:
        if gate.name == name:
            return gate.status
    raise AssertionError(f"missing gate {name}")


def _stub_commands(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_when: str | None = None,
) -> list[list[str]]:
    """Record subprocess commands and return canned success or one failure."""
    recorded: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        recorded.append(list(command))
        joined = " ".join(command)
        failed = fail_when is not None and fail_when in joined
        return SimpleNamespace(
            returncode=1 if failed else 0,
            stdout="",
            stderr="gate failed" if failed else "",
        )

    monkeypatch.setattr("hoop_vision.harness.verify.subprocess.run", fake_run)
    return recorded


def _stub_doctor(monkeypatch: pytest.MonkeyPatch, *, live_eval_ready: bool) -> None:
    """Return a canned doctor report so verify tests ignore live-eval assets."""

    def fake_doctor(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(live_eval_ready=live_eval_ready)

    monkeypatch.setattr("hoop_vision.harness.verify.run_doctor", fake_doctor)


def test_mocked_gates_write_passed_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default verify records passed gates and writes report.json."""
    recorded = _stub_commands(monkeypatch)
    output_root = tmp_path / "artifacts" / "verify"
    report = run_verify(output_root=output_root, repo_root=tmp_path)
    payload = _load_report(output_root, report.run_id)

    assert report.passed is True
    assert report.exit_code == 0
    assert payload["run_id"] == report.run_id
    assert payload["passed"] is True
    statuses = {gate["name"]: gate["status"] for gate in payload["gates"]}
    for name in DEFAULT_GATE_NAMES:
        assert statuses[name] == "passed"
        assert _gate_status(report, name) == "passed"
    joined = [" ".join(command) for command in recorded]
    assert any("ruff" in item and "check" in item for item in joined)
    assert any("playwright" in item for item in joined)
    assert any("run_qa.py" in item for item in joined)


def test_failed_gate_marks_report_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed required gate sets passed false and a non-zero exit code."""
    _stub_commands(monkeypatch, fail_when="ruff check")
    output_root = tmp_path / "artifacts" / "verify"
    report = run_verify(output_root=output_root, repo_root=tmp_path)
    payload = _load_report(output_root, report.run_id)

    assert report.passed is False
    assert report.exit_code != 0
    assert payload["passed"] is False
    assert _gate_status(report, "ruff_check") == "failed"


def test_failed_gate_detail_includes_failure_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed gate detail keeps a useful output tail, not only the first banner line."""
    banner = "===== pytest session starts ====="
    failure = "FAILED tests/test_example.py::test_broken - AssertionError"
    stdout = "\n".join([banner, "collected 1 item", "", failure, "1 failed in 0.01s"])

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        joined = " ".join(command)
        failed = "pytest" in joined and "ruff" not in joined
        return SimpleNamespace(
            returncode=1 if failed else 0,
            stdout=stdout if failed else "",
            stderr="",
        )

    monkeypatch.setattr("hoop_vision.harness.verify.subprocess.run", fake_run)
    output_root = tmp_path / "artifacts" / "verify"
    report = run_verify(output_root=output_root, repo_root=tmp_path)
    payload = _load_report(output_root, report.run_id)
    pytest_gate = next(gate for gate in payload["gates"] if gate["name"] == "pytest")
    detail = str(pytest_gate["detail"])

    assert report.passed is False
    assert pytest_gate["status"] == "failed"
    assert failure in detail
    assert detail != banner
    assert "1 failed in 0.01s" in detail


def test_decode_failure_writes_report_and_marks_gate_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A decode error still writes report.json and records the gate as failed."""

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        joined = " ".join(command)
        if "ruff" in joined and "check" in joined:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("hoop_vision.harness.verify.subprocess.run", fake_run)
    output_root = tmp_path / "artifacts" / "verify"
    report = run_verify(output_root=output_root, repo_root=tmp_path)
    payload = _load_report(output_root, report.run_id)

    assert report.passed is False
    assert payload["passed"] is False
    assert _gate_status(report, "ruff_check") == "failed"
    assert (output_root / report.run_id / "report.json").is_file()
    ruff_gate = next(gate for gate in payload["gates"] if gate["name"] == "ruff_check")
    assert str(ruff_gate["detail"])


def test_os_failure_writes_report_and_marks_gate_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OS error still writes report.json and records the gate as failed."""

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        joined = " ".join(command)
        if "ruff" in joined and "check" in joined:
            raise OSError("uv is not available")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("hoop_vision.harness.verify.subprocess.run", fake_run)
    output_root = tmp_path / "artifacts" / "verify"
    report = run_verify(output_root=output_root, repo_root=tmp_path)
    payload = _load_report(output_root, report.run_id)

    assert report.passed is False
    assert payload["passed"] is False
    assert _gate_status(report, "ruff_check") == "failed"
    assert (output_root / report.run_id / "report.json").is_file()
    ruff_gate = next(gate for gate in payload["gates"] if gate["name"] == "ruff_check")
    assert "uv is not available" in str(ruff_gate["detail"])


def test_subprocess_decodes_utf8_with_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify gates decode subprocess output as UTF-8 and replace bad bytes."""
    seen: list[dict[str, object]] = []

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        seen.append(dict(kwargs))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("hoop_vision.harness.verify.subprocess.run", fake_run)
    run_verify(output_root=tmp_path / "artifacts" / "verify", repo_root=tmp_path)

    assert seen
    for kwargs in seen:
        assert kwargs.get("encoding") == "utf-8"
        assert kwargs.get("errors") == "replace"


def test_skip_e2e_marks_playwright_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--skip-e2e records Playwright as skipped and does not run it."""
    recorded = _stub_commands(monkeypatch)
    output_root = tmp_path / "artifacts" / "verify"
    report = run_verify(output_root=output_root, repo_root=tmp_path, skip_e2e=True)
    payload = _load_report(output_root, report.run_id)
    statuses = {gate["name"]: gate["status"] for gate in payload["gates"]}

    assert report.passed is True
    assert statuses["playwright"] == "skipped"
    assert _gate_status(report, "playwright") == "skipped"
    assert not any("playwright" in " ".join(command) for command in recorded)


def test_live_skips_when_doctor_is_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--live records SKIP when doctor is not ready and CPU gates still pass."""
    recorded = _stub_commands(monkeypatch)
    _stub_doctor(monkeypatch, live_eval_ready=False)
    output_root = tmp_path / "artifacts" / "verify"
    report = run_verify(output_root=output_root, repo_root=tmp_path, live=True)
    payload = _load_report(output_root, report.run_id)
    live_gate = next(gate for gate in payload["gates"] if gate["name"] == "live_eval")

    assert report.passed is True
    assert report.exit_code == 0
    assert live_gate["status"] == "skipped"
    assert _gate_status(report, "live_eval") == "skipped"
    assert not any("run_live_eval.py" in " ".join(command) for command in recorded)


def test_live_skips_when_eval_script_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--live skips with a report note when the live-eval CLI is absent."""
    recorded = _stub_commands(monkeypatch)
    _stub_doctor(monkeypatch, live_eval_ready=True)
    output_root = tmp_path / "artifacts" / "verify"
    report = run_verify(output_root=output_root, repo_root=tmp_path, live=True)
    payload = _load_report(output_root, report.run_id)
    live_gate = next(gate for gate in payload["gates"] if gate["name"] == "live_eval")

    assert report.passed is True
    assert live_gate["status"] == "skipped"
    assert "run_live_eval.py" in str(live_gate["detail"])
    assert not any("run_live_eval.py" in " ".join(command) for command in recorded)
