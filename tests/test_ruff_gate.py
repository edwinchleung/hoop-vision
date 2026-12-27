"""Ensure Ruff rejects unused imports (CI merge gate)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ruff_rejects_unused_import(tmp_path: Path) -> None:
    """A file with an unused import must fail `ruff check`."""
    bad_file = tmp_path / "unused_import.py"
    bad_file.write_text("import json\n", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-m", "ruff", "check", str(bad_file)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "F401" in completed.stdout + completed.stderr
