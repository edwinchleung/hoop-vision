"""Version stamps and provenance helpers for processing runs."""

from __future__ import annotations

import hashlib
import secrets
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import hoop_vision

SCHEMA_VERSION = 1
PIPELINE_VERSION = "0.2.1"


@dataclass(frozen=True, slots=True)
class GitState:
    """Git commit identity and working-tree cleanliness."""

    sha: str
    dirty: bool


@dataclass(frozen=True, slots=True)
class VersionStamp:
    """Comparable provenance bundle for a processing run."""

    package_version: str
    schema_version: int
    pipeline_version: str
    git_sha: str
    git_dirty: bool
    run_id: str
    created_at: str


def package_version() -> str:
    """Return the installed HoopVision package version."""
    return hoop_vision.__version__


def _resolve_repo_root(repo_root: Path | None) -> Path | None:
    if repo_root is not None:
        return repo_root
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").is_dir():
            return parent
    return None


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, OSError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def git_state(repo_root: Path | None = None) -> GitState:
    """Return git SHA and whether the working tree is dirty."""
    root = _resolve_repo_root(repo_root)
    if root is None:
        return GitState(sha="unknown", dirty=True)

    sha = _run_git(["rev-parse", "HEAD"], root) or "unknown"
    dirty_output = _run_git(["status", "--porcelain"], root)
    if dirty_output is None:
        return GitState(sha=sha, dirty=True)
    return GitState(sha=sha, dirty=bool(dirty_output))


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def new_run_id() -> str:
    """Return a unique run identifier (UTC timestamp + random suffix)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = secrets.token_hex(3)
    return f"{stamp}-{suffix}"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def collect_stamp(repo_root: Path | None = None) -> VersionStamp:
    """Collect a full version stamp for the current environment."""
    git = git_state(repo_root)
    return VersionStamp(
        package_version=package_version(),
        schema_version=SCHEMA_VERSION,
        pipeline_version=PIPELINE_VERSION,
        git_sha=git.sha,
        git_dirty=git.dirty,
        run_id=new_run_id(),
        created_at=_utc_now_iso(),
    )


__all__ = [
    "PIPELINE_VERSION",
    "SCHEMA_VERSION",
    "GitState",
    "VersionStamp",
    "collect_stamp",
    "file_sha256",
    "git_state",
    "new_run_id",
    "package_version",
]
