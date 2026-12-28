"""Version stamp helpers."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hoop_vision import __version__
from hoop_vision.versioning import (
    PIPELINE_VERSION,
    SCHEMA_VERSION,
    VersionStamp,
    collect_stamp,
    file_sha256,
    git_state,
    new_run_id,
    package_version,
)


def test_collect_stamp_has_required_fields_and_versions() -> None:
    """Stamp includes versions and provenance fields."""
    stamp = collect_stamp()
    assert isinstance(stamp, VersionStamp)
    assert stamp.package_version == __version__ == package_version()
    assert stamp.schema_version == SCHEMA_VERSION == 1
    assert stamp.pipeline_version == PIPELINE_VERSION == "0.5.0"
    assert isinstance(stamp.git_sha, str) and stamp.git_sha
    assert isinstance(stamp.git_dirty, bool)
    assert isinstance(stamp.run_id, str) and stamp.run_id
    assert isinstance(stamp.created_at, str) and stamp.created_at


def test_git_state_sha_and_dirty_flag(repo_root: Path) -> None:
    """Untracked probe leaves dirty True (or flips it to True)."""
    before = git_state(repo_root)
    assert isinstance(before.dirty, bool)
    assert before.sha
    marker = repo_root / ".versioning_dirty_probe"
    try:
        marker.write_text("probe", encoding="utf-8")
        after = git_state(repo_root)
        assert after.dirty is True
        assert not before.dirty or after.dirty
    finally:
        marker.unlink(missing_ok=True)


def test_file_sha256_stable_hex_digest(tmp_path: Path) -> None:
    """File hash is stable and 64 lowercase hex characters."""
    path = tmp_path / "payload.bin"
    path.write_bytes(b"hoop-vision")
    digest = file_sha256(path)
    assert digest == file_sha256(path)
    assert len(digest) == 64
    assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_file_sha256_missing_raises() -> None:
    """Missing files raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        file_sha256(Path("/nonexistent/hoop-vision-missing.bin"))


def test_file_sha256_zero_byte_raises(tmp_path: Path) -> None:
    """Zero-byte files raise FileNotFoundError."""
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        file_sha256(path)


def test_git_state_non_git_directory(tmp_path: Path) -> None:
    """Outside a git repo, sha is unknown and dirty is True."""
    state = git_state(tmp_path)
    assert state.sha == "unknown"
    assert state.dirty is True


def test_new_run_id_unique() -> None:
    """Each run id is distinct."""
    ids = {new_run_id() for _ in range(20)}
    assert len(ids) == 20


@pytest.fixture
def repo_root() -> Path:
    """Repository root (this project)."""
    return Path(__file__).resolve().parents[1]
