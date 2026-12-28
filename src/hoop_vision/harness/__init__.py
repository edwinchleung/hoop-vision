"""Agent harness helpers for git hygiene, commit guards, and environment doctor."""

from hoop_vision.harness.doctor import DoctorReport, format_summary, run_doctor
from hoop_vision.harness.hygiene import (
    git_command_never_commit_paths,
    is_never_commit_path,
    never_commit_paths,
    staged_never_commit_paths,
)

__all__ = [
    "DoctorReport",
    "format_summary",
    "git_command_never_commit_paths",
    "is_never_commit_path",
    "never_commit_paths",
    "run_doctor",
    "staged_never_commit_paths",
]
