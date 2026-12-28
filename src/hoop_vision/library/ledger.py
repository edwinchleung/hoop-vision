"""Persist accepted, rejected, and failed inbox ingest results by content hash."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

LEDGER_NAME = "ingest-ledger.json"
SKIP_STATUSES = frozenset({"accepted", "rejected"})
LEDGER_STATUSES = frozenset({"accepted", "rejected", "failed"})


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One resume-ledger row keyed by content hash and pipeline version."""

    content_hash: str
    pipeline_version: str
    status: str
    player_id: str
    clip_stem: str
    shot_id: str | None = None
    run_id: str | None = None
    reason: str | None = None


class IngestLedger:
    """In-memory ledger with atomic JSON persistence under the library root."""

    def __init__(self, path: Path, entries: Sequence[LedgerEntry] | None = None) -> None:
        self.path = Path(path)
        self._entries = list(entries or ())
        self._index = {
            (entry.content_hash, entry.pipeline_version): index
            for index, entry in enumerate(self._entries)
        }

    @classmethod
    def load(cls, path: Path) -> IngestLedger:
        """Load a ledger file, or return an empty ledger when the file is missing."""
        ledger_path = Path(path)
        if not ledger_path.is_file():
            return cls(ledger_path)
        payload = json.loads(ledger_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping) or "entries" not in payload:
            raise ValueError("ingest ledger must contain an entries list")
        raw_entries = payload["entries"]
        if not isinstance(raw_entries, list):
            raise ValueError("ingest ledger entries must be a list")
        return cls(ledger_path, [_entry_from_mapping(item) for item in raw_entries])

    def lookup(self, content_hash: str, pipeline_version: str) -> LedgerEntry | None:
        """Return the stored entry for this hash and pipeline version, if any."""
        index = self._index.get((content_hash, pipeline_version))
        if index is None:
            return None
        return self._entries[index]

    def skip_entry(self, content_hash: str, pipeline_version: str) -> LedgerEntry | None:
        """Return an accepted or rejected entry that should not be reprocessed."""
        entry = self.lookup(content_hash, pipeline_version)
        if entry is None or entry.status not in SKIP_STATUSES:
            return None
        return entry

    def upsert(self, entry: LedgerEntry) -> None:
        """Insert or replace the row for this hash and pipeline version."""
        key = (entry.content_hash, entry.pipeline_version)
        index = self._index.get(key)
        if index is None:
            self._index[key] = len(self._entries)
            self._entries.append(entry)
            return
        self._entries[index] = entry

    def accepted_for(self, pipeline_version: str) -> list[LedgerEntry]:
        """Return accepted rows for the given pipeline version."""
        return [
            entry
            for entry in self._entries
            if entry.pipeline_version == pipeline_version and entry.status == "accepted"
        ]

    def save(self) -> None:
        """Write the ledger via a same-directory temp file, then replace."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"entries": [_entry_to_mapping(entry) for entry in self._entries]}
        tmp_path = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, self.path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


def _entry_from_mapping(payload: object) -> LedgerEntry:
    if not isinstance(payload, Mapping):
        raise ValueError("ingest ledger entry must be an object")
    status = str(payload.get("status", "")).strip()
    if status not in LEDGER_STATUSES:
        raise ValueError(f"ingest ledger status must be one of {sorted(LEDGER_STATUSES)}")
    content_hash = str(payload.get("content_hash", "")).strip()
    pipeline_version = str(payload.get("pipeline_version", "")).strip()
    player_id = str(payload.get("player_id", "")).strip()
    clip_stem = str(payload.get("clip_stem", "")).strip()
    if not content_hash or not pipeline_version or not player_id or not clip_stem:
        raise ValueError("ingest ledger entry missing identity fields")
    return LedgerEntry(
        content_hash=content_hash,
        pipeline_version=pipeline_version,
        status=status,
        player_id=player_id,
        clip_stem=clip_stem,
        shot_id=_optional_text(payload.get("shot_id")),
        run_id=_optional_text(payload.get("run_id")),
        reason=_optional_text(payload.get("reason")),
    )


def _entry_to_mapping(entry: LedgerEntry) -> dict[str, object]:
    return {
        "content_hash": entry.content_hash,
        "pipeline_version": entry.pipeline_version,
        "status": entry.status,
        "player_id": entry.player_id,
        "clip_stem": entry.clip_stem,
        "shot_id": entry.shot_id,
        "run_id": entry.run_id,
        "reason": entry.reason,
    }


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
