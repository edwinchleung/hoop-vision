"""Never-commit path checks for git hygiene and commit guards."""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath

VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".ogv"})
WEIGHT_SUFFIXES = frozenset({".pt", ".pth", ".onnx", ".task"})
ARRAY_SUFFIXES = frozenset({".npz", ".npy"})
NEVER_COMMIT_SUFFIXES = VIDEO_SUFFIXES | WEIGHT_SUFFIXES | ARRAY_SUFFIXES
_GIT_ADD_FLAGS_WITH_VALUE = frozenset({"--chmod", "--pathspec-from-file"})
_GIT_COMMIT_FLAGS_WITH_VALUE = frozenset(
    {
        "-m",
        "--message",
        "-F",
        "--file",
        "-C",
        "--reuse-message",
        "-c",
        "--reedit-message",
        "--author",
        "--date",
        "--cleanup",
        "-t",
        "--template",
        "--fixup",
        "--squash",
        "--trailer",
    }
)
_GIT_COMMIT_SHORT_FLAGS_WITH_VALUE = frozenset({"m", "F", "C", "c", "t"})
_COMMAND_SPLITTERS = ("&&", "||", ";")


def normalize_repo_path(path: str | Path) -> str:
    """Return a POSIX path with collapsed ./ prefixes."""
    text = str(path).replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text


def is_never_commit_path(path: str | Path) -> bool:
    """Return True when the path matches the never-commit set."""
    posix = normalize_repo_path(path)
    if not posix or posix.endswith("/"):
        return False
    parts = tuple(part for part in PurePosixPath(posix).parts if part not in {"/", ""})
    if not parts:
        return False
    name = parts[-1]
    lower_name = name.lower()
    suffix = PurePosixPath(lower_name).suffix
    if suffix in NEVER_COMMIT_SUFFIXES:
        return True
    if lower_name == ".env" or (lower_name.startswith(".env.") and lower_name != ".env.example"):
        return True
    lower_parts = tuple(part.lower() for part in parts)
    if (
        len(lower_parts) >= 3
        and lower_parts[-3] == "data"
        and lower_parts[-2] == "library"
        and lower_parts[-1] in {"library.json", "ingest-ledger.json"}
    ):
        return True
    return (
        len(lower_parts) >= 3
        and lower_parts[-3] == "data"
        and lower_parts[-2] == "catalog"
        and lower_parts[-1].endswith(".sqlite")
    )


def never_commit_paths(paths: Iterable[str | Path]) -> list[str]:
    """Return never-commit paths from the given list, preserving order."""
    blocked: list[str] = []
    seen: set[str] = set()
    for path in paths:
        posix = normalize_repo_path(path)
        if posix in seen or not is_never_commit_path(posix):
            continue
        seen.add(posix)
        blocked.append(posix)
    return blocked


def staged_never_commit_paths(repo_root: Path) -> list[str]:
    """Return never-commit paths currently staged for commit."""
    staged = _git_lines(repo_root, "diff", "--cached", "--name-only", "--diff-filter=ACMR")
    return never_commit_paths(staged)


def git_command_never_commit_paths(
    command: str,
    *,
    repo_root: Path,
    cwd: Path | None = None,
) -> list[str]:
    """Return never-commit paths a git add or git commit command would stage."""
    workdir = cwd if cwd is not None else repo_root
    blocked: list[str] = []
    for segment in _split_commands(command):
        blocked.extend(_segment_never_commit_paths(segment, repo_root=repo_root, cwd=workdir))
    return never_commit_paths(blocked)


def _git_lines(repo_root: Path, *args: str) -> list[str]:
    """Return non-empty stdout lines from a git command."""
    completed = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return []
    return [line for line in completed.stdout.splitlines() if line]


def _split_commands(command: str) -> list[str]:
    """Split a shell string on &&, ||, and ; without a full shell parser."""
    segments = [command]
    for splitter in _COMMAND_SPLITTERS:
        next_segments: list[str] = []
        for segment in segments:
            next_segments.extend(part.strip() for part in segment.split(splitter))
        segments = next_segments
    return [segment for segment in segments if segment]


def _tokenize(command: str) -> list[str]:
    """Split a command into tokens, keeping Windows backslashes intact."""
    try:
        return shlex.split(command, posix=os.name != "nt")
    except ValueError:
        return command.split()


def _segment_never_commit_paths(segment: str, *, repo_root: Path, cwd: Path) -> list[str]:
    """Return never-commit paths for one git add or git commit segment."""
    tokens = _tokenize(segment)
    git_index = _git_executable_index(tokens)
    if git_index is None:
        return []
    subcommand, args = _git_subcommand(tokens[git_index + 1 :])
    if subcommand == "add":
        return _add_never_commit_paths(args, repo_root=repo_root, cwd=cwd)
    if subcommand == "commit":
        return _commit_never_commit_paths(args, repo_root=repo_root, cwd=cwd)
    return []


def _git_executable_index(tokens: Sequence[str]) -> int | None:
    """Return the index of a git executable token, if present."""
    for index, token in enumerate(tokens):
        name = Path(token.strip("\"'")).name.lower()
        if name in {"git", "git.exe"}:
            return index
    return None


def _git_subcommand(tokens: Sequence[str]) -> tuple[str | None, list[str]]:
    """Return the git subcommand and remaining args, skipping global options."""
    index = 0
    while index < len(tokens):
        token = tokens[index].strip("\"'")
        if token in {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}:
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        return token.lower(), [item.strip("\"'") for item in tokens[index + 1 :]]
    return None, []


def _add_never_commit_paths(args: Sequence[str], *, repo_root: Path, cwd: Path) -> list[str]:
    """Return never-commit paths that git add would stage."""
    force = False
    pathspecs: list[str] = []
    index = 0
    seen_dashdash = False
    while index < len(args):
        token = args[index]
        if not seen_dashdash and token == "--":
            seen_dashdash = True
            index += 1
            continue
        if not seen_dashdash and token in _GIT_ADD_FLAGS_WITH_VALUE:
            index += 2
            continue
        if not seen_dashdash and token.startswith("-"):
            if token in {"-f", "--force"} or (
                token.startswith("-") and "f" in token[1:] and not token.startswith("--")
            ):
                force = True
            index += 1
            continue
        pathspecs.append(token)
        index += 1

    blocked = never_commit_paths(_resolve_pathspecs(pathspecs, repo_root=repo_root, cwd=cwd))
    if force:
        scan_roots = pathspecs or ["."]
        blocked.extend(_disk_never_commit_paths(scan_roots, repo_root=repo_root, cwd=cwd))
    return blocked


def _commit_never_commit_paths(args: Sequence[str], *, repo_root: Path, cwd: Path) -> list[str]:
    """Return never-commit paths that git commit would include."""
    include_unstaged = False
    pathspecs: list[str] = []
    index = 0
    seen_dashdash = False
    while index < len(args):
        token = args[index]
        if not seen_dashdash and token == "--":
            seen_dashdash = True
            index += 1
            continue
        if not seen_dashdash and _commit_flag_takes_next_value(token):
            if _commit_short_flag_includes_all(token):
                include_unstaged = True
            index += 2
            continue
        if not seen_dashdash and token.startswith("-"):
            if _commit_short_flag_includes_all(token) or token == "--all":
                include_unstaged = True
            index += 1
            continue
        pathspecs.append(token)
        index += 1

    blocked = staged_never_commit_paths(repo_root)
    blocked.extend(never_commit_paths(_resolve_pathspecs(pathspecs, repo_root=repo_root, cwd=cwd)))
    if include_unstaged:
        unstaged = _git_lines(repo_root, "diff", "--name-only", "--diff-filter=ACMR")
        blocked.extend(never_commit_paths(unstaged))
    return blocked


def _commit_flag_takes_next_value(token: str) -> bool:
    """Return True when a git commit flag consumes the following argument."""
    if token in _GIT_COMMIT_FLAGS_WITH_VALUE:
        return True
    if not token.startswith("-") or token.startswith("--") or len(token) < 2:
        return False
    body = token[1:]
    for index, char in enumerate(body):
        if char in _GIT_COMMIT_SHORT_FLAGS_WITH_VALUE:
            return index == len(body) - 1
    return False


def _commit_short_flag_includes_all(token: str) -> bool:
    """Return True when a short git commit flag bundle includes -a."""
    if token in {"-a", "--all"}:
        return True
    if not token.startswith("-") or token.startswith("--") or len(token) < 2:
        return False
    for char in token[1:]:
        if char in _GIT_COMMIT_SHORT_FLAGS_WITH_VALUE:
            return False
        if char == "a":
            return True
    return False


def _resolve_pathspecs(pathspecs: Sequence[str], *, repo_root: Path, cwd: Path) -> list[str]:
    """Return repo-relative POSIX paths for git pathspecs when possible."""
    resolved: list[str] = []
    for spec in pathspecs:
        if spec in {".", ":/", "*"}:
            resolved.append(spec)
            continue
        candidate = Path(spec)
        absolute = candidate if candidate.is_absolute() else (cwd / candidate)
        try:
            relative = absolute.resolve().relative_to(repo_root.resolve())
            resolved.append(relative.as_posix())
        except (OSError, ValueError):
            resolved.append(normalize_repo_path(spec))
    return resolved


def _disk_never_commit_paths(
    pathspecs: Sequence[str],
    *,
    repo_root: Path,
    cwd: Path,
) -> list[str]:
    """Return never-commit files that exist under force-added pathspecs."""
    found: list[str] = []
    for spec in pathspecs:
        target = Path(spec)
        absolute = target if target.is_absolute() else (cwd / target)
        if spec in {".", ":/", "*"}:
            absolute = repo_root
        if absolute.is_file():
            found.append(_relative_or_raw(absolute, repo_root))
            continue
        if not absolute.is_dir():
            found.append(normalize_repo_path(spec))
            continue
        for file_path in absolute.rglob("*"):
            if not file_path.is_file():
                continue
            if ".git" in file_path.parts:
                continue
            found.append(_relative_or_raw(file_path, repo_root))
    return never_commit_paths(found)


def _relative_or_raw(path: Path, repo_root: Path) -> str:
    """Return a repo-relative POSIX path, or the raw path if outside the repo."""
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except (OSError, ValueError):
        return normalize_repo_path(path)
