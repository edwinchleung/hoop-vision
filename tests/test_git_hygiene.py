"""Git never-commit hygiene checks for tracked and staged paths."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from hoop_vision.harness import (
    git_command_never_commit_paths,
    is_never_commit_path,
    never_commit_paths,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GUARD_SCRIPT = REPO_ROOT / ".cursor" / "hooks" / "guard_forbidden.py"
HOOKS_JSON = REPO_ROOT / ".cursor" / "hooks.json"


def _git_ls_files() -> list[str]:
    """Return paths currently tracked by git."""
    completed = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in completed.stdout.splitlines() if line]


def _run_guard(command: str) -> dict[str, object]:
    """Invoke the Cursor commit guard with a beforeShellExecution payload."""
    payload = json.dumps({"command": command, "cwd": str(REPO_ROOT), "sandbox": False})
    completed = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT)],
        cwd=REPO_ROOT,
        input=payload,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_current_tree_has_no_never_commit_paths() -> None:
    """Tracked files from git ls-files must not include never-commit paths."""
    blocked = never_commit_paths(_git_ls_files())
    assert blocked == []


def test_fake_tracked_mp4_fails_the_checker() -> None:
    """A fake tracked .mp4 path fails the never-commit matcher."""
    fake_mp4 = "clips/fake_shot.mp4"
    assert is_never_commit_path(fake_mp4)
    assert never_commit_paths(["README.md", fake_mp4]) == [fake_mp4]


def test_never_commit_set_matches_house_rules() -> None:
    """Videos, weights, arrays, secrets, catalogs, and library JSON artifacts are blocked."""
    blocked = [
        "highlight.mp4",
        "clip.avi",
        "clip.mov",
        "clip.mkv",
        "clip.webm",
        "clip.ogv",
        "model.pt",
        "model.pth",
        "pose.onnx",
        "hand.task",
        "pose.npz",
        "pose.npy",
        ".env",
        ".env.local",
        "web/.env.production",
        "data/catalog/shots.sqlite",
        "data/library/library.json",
        r"data\library\library.json",
        "data/library/ingest-ledger.json",
        r"data\library\ingest-ledger.json",
    ]
    for path in blocked:
        assert is_never_commit_path(path), path


def test_allowed_paths_are_not_never_commit() -> None:
    """Placeholders, .env.example, and the library manifest stay allowed."""
    allowed = [
        "README.md",
        ".env.example",
        "data/catalog/.gitkeep",
        "data/library/.gitkeep",
        "data/library/manifest.json",
        "data/raw/.gitkeep",
        "src/hoop_vision/harness/hygiene.py",
    ]
    for path in allowed:
        assert not is_never_commit_path(path), path
    assert never_commit_paths(allowed) == []


def test_guard_denies_git_add_of_video() -> None:
    """The Cursor guard denies git add of a never-commit video path."""
    result = _run_guard("git add clips/fake_shot.mp4")
    assert result["permission"] == "deny"
    assert "user_message" in result
    assert "agent_message" in result


def test_guard_allows_git_add_of_source() -> None:
    """The Cursor guard allows git add of a normal source path."""
    result = _run_guard("git add src/hoop_vision/harness/hygiene.py")
    assert result == {"permission": "allow"}


def test_guard_allows_git_commit_when_index_is_clean_of_forbidden() -> None:
    """The Cursor guard allows git commit when staged files are allowed."""
    result = _run_guard("git commit -m chore")
    assert result["permission"] == "allow"


def _before_shell_hook() -> dict[str, object]:
    """Return the Cursor beforeShellExecution commit-guard hook entry."""
    payload = json.loads(HOOKS_JSON.read_text(encoding="utf-8"))
    hooks = payload["hooks"]["beforeShellExecution"]
    assert len(hooks) == 1
    return hooks[0]


def test_cursor_hook_fails_closed() -> None:
    """A crashed or missing commit guard must block git add and git commit."""
    assert _before_shell_hook()["failClosed"] is True


def test_cursor_hook_matcher_is_case_insensitive() -> None:
    """Windows git add/commit commands must still trigger the Cursor matcher."""
    matcher = str(_before_shell_hook()["matcher"])
    compiled = re.compile(matcher)
    for command in (
        "git add clips/fake_shot.mp4",
        "GIT ADD clips/fake_shot.mp4",
        "Git Commit -am chore",
        "git.exe commit -m chore",
    ):
        assert compiled.search(command), command
    assert compiled.search("git status") is None


def test_commit_message_is_not_parsed_as_pathspec() -> None:
    """git commit -m/-am values are messages, even when they look like never-commit paths."""
    for command in (
        "git commit -m highlight.mp4",
        "git commit -am highlight.mp4",
        "git commit -am clip.mp4",
    ):
        blocked = git_command_never_commit_paths(command, repo_root=REPO_ROOT, cwd=REPO_ROOT)
        assert blocked == [], command
        assert _run_guard(command)["permission"] == "allow"


def test_guard_denies_uppercase_git_add_of_video() -> None:
    """Uppercase GIT ADD of a never-commit video path is still denied."""
    result = _run_guard("GIT ADD clips/fake_shot.mp4")
    assert result["permission"] == "deny"
