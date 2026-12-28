"""Deny git add or git commit commands that would stage never-commit paths."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _emit(payload: dict[str, str]) -> None:
    """Write one Cursor permission response to stdout."""
    print(json.dumps(payload))


def main() -> None:
    """Read beforeShellExecution JSON from stdin and allow or deny the command."""
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from hoop_vision.harness.hygiene import git_command_never_commit_paths

    try:
        incoming = json.load(sys.stdin)
    except json.JSONDecodeError:
        _emit(
            {
                "permission": "deny",
                "user_message": "Commit guard could not parse hook input.",
                "agent_message": (
                    "The never-commit guard received invalid JSON and blocked the command."
                ),
            }
        )
        return

    command = str(incoming.get("command") or "")
    cwd_value = incoming.get("cwd") or str(ROOT)
    blocked = git_command_never_commit_paths(
        command,
        repo_root=ROOT,
        cwd=Path(str(cwd_value)),
    )
    if not blocked:
        _emit({"permission": "allow"})
        return

    listed = ", ".join(blocked)
    message = f"Never-commit paths cannot be staged: {listed}"
    _emit(
        {
            "permission": "deny",
            "user_message": message,
            "agent_message": (
                f"{message}. Unstage them and keep videos, weights, arrays, "
                "secrets, catalogs, and library.json out of git."
            ),
        }
    )


if __name__ == "__main__":
    main()
