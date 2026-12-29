"""Load and validate inbox clip sidecar JSON."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hoop_vision.data.schema import parse_source_type
from hoop_vision.ingest.cues import LockCueError, LockCues, optional_lock_cues_from_mapping

REQUIRED_FIELDS = (
    "player_id",
    "player_name",
    "source_type",
    "shooting_side",
    "license",
)
SHOOTING_SIDES = frozenset({"right", "left"})


class SidecarError(ValueError):
    """Raised when an inbox sidecar is missing or invalid."""


@dataclass(frozen=True, slots=True)
class InboxSidecar:
    """Validated sidecar fields for one inbox clip."""

    player_id: str
    player_name: str
    source_type: str
    shooting_side: str
    license: str
    source_url: str
    provenance: str
    lock_cues: LockCues = LockCues()


def load_inbox_sidecar(path: Path, *, folder_player_id: str) -> InboxSidecar:
    """Return a validated sidecar; player_id must match the inbox folder name."""
    sidecar_path = Path(path)
    if not sidecar_path.is_file():
        raise SidecarError(f"missing sidecar: {sidecar_path}")
    try:
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SidecarError(f"sidecar is not valid JSON: {sidecar_path}") from exc
    if not isinstance(payload, Mapping):
        raise SidecarError("sidecar must be a JSON object")
    return parse_inbox_sidecar(payload, folder_player_id=folder_player_id)


def parse_inbox_sidecar(payload: Mapping[str, object], *, folder_player_id: str) -> InboxSidecar:
    """Validate sidecar fields; player_id must match the inbox folder name."""
    missing = [key for key in REQUIRED_FIELDS if key not in payload]
    if missing:
        raise SidecarError(f"sidecar missing fields: {missing}")
    player_id = _require_nonempty(payload["player_id"], "player_id")
    if player_id != folder_player_id:
        raise SidecarError(
            f"sidecar player_id {player_id!r} does not match folder {folder_player_id!r}"
        )
    player_name = _require_nonempty(payload["player_name"], "player_name")
    try:
        source_type = parse_source_type(str(payload["source_type"]).strip())
    except ValueError as exc:
        raise SidecarError(str(exc)) from exc
    shooting_side = str(payload["shooting_side"]).strip()
    if shooting_side not in SHOOTING_SIDES:
        raise SidecarError('shooting_side must be "right" or "left"')
    license_text = _require_nonempty(payload["license"], "license")
    source_url = _optional_text(payload.get("source_url"))
    provenance = _optional_text(payload.get("provenance"))
    if not source_url and not provenance:
        raise SidecarError("sidecar requires source_url or provenance")
    try:
        lock_cues = optional_lock_cues_from_mapping(dict(payload))
    except LockCueError as exc:
        raise SidecarError(str(exc)) from exc
    return InboxSidecar(
        player_id=player_id,
        player_name=player_name,
        source_type=source_type,
        shooting_side=shooting_side,
        license=license_text,
        source_url=source_url,
        provenance=provenance,
        lock_cues=lock_cues,
    )


def _require_nonempty(value: object, field: str) -> str:
    text = str(value).strip() if value is not None else ""
    if not text:
        raise SidecarError(f"sidecar missing {field}")
    return text


def _optional_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()
