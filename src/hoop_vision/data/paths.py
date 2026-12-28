"""Resolve data directory paths from HOOP_DATA_ROOT or package defaults."""

from __future__ import annotations

import os
from pathlib import Path

from hoop_vision.data.schema import DEFAULT_CATALOG_PATH, DEFAULT_PROCESSED_ROOT

DEFAULT_LIBRARY_ROOT = Path("data/library")
DEFAULT_INBOX_ROOT = Path("data/inbox")


def resolve_data_roots() -> tuple[Path, Path]:
    """Return processed and catalog paths from HOOP_DATA_ROOT or package defaults."""
    data_root = os.environ.get("HOOP_DATA_ROOT", "").strip()
    if not data_root:
        return DEFAULT_PROCESSED_ROOT, DEFAULT_CATALOG_PATH
    root = Path(data_root)
    return root / "processed", root / "catalog" / "shots.sqlite"


def resolve_library_root() -> Path:
    """Return the library directory from HOOP_DATA_ROOT or the package default."""
    data_root = os.environ.get("HOOP_DATA_ROOT", "").strip()
    if data_root:
        return Path(data_root) / "library"
    return DEFAULT_LIBRARY_ROOT


def resolve_inbox_root() -> Path:
    """Return the inbox directory from HOOP_DATA_ROOT or the package default."""
    data_root = os.environ.get("HOOP_DATA_ROOT", "").strip()
    if data_root:
        return Path(data_root) / "inbox"
    return DEFAULT_INBOX_ROOT


def resolve_builder_roots(
    *,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
) -> tuple[Path, Path]:
    """Return processed and catalog paths, honoring explicit overrides when set."""
    env_processed, env_catalog = resolve_data_roots()
    return (
        env_processed if processed_root is None else processed_root,
        env_catalog if catalog_path is None else catalog_path,
    )
