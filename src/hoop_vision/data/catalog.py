"""SQLite catalog for processed shot runs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from hoop_vision.data.schema import CatalogRow, ShotMeta

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS shots (
    shot_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    pipeline_version TEXT NOT NULL,
    git_sha TEXT NOT NULL,
    git_dirty INTEGER NOT NULL,
    source_type TEXT NOT NULL,
    player_name TEXT,
    fps REAL NOT NULL,
    frame_count INTEGER NOT NULL,
    camera_notes TEXT NOT NULL,
    quality_flags TEXT NOT NULL,
    labels TEXT NOT NULL,
    created_at TEXT NOT NULL,
    record_dir TEXT NOT NULL,
    PRIMARY KEY (shot_id, run_id)
)
"""

_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_shots_player ON shots(player_name)",
    "CREATE INDEX IF NOT EXISTS idx_shots_source ON shots(source_type)",
    "CREATE INDEX IF NOT EXISTS idx_shots_created ON shots(created_at)",
)


def connect_catalog(catalog_path: Path) -> sqlite3.Connection:
    """Open the catalog database and ensure the shots table exists."""
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(catalog_path)
    connection.row_factory = sqlite3.Row
    connection.execute(_CREATE_SQL)
    for statement in _INDEX_SQL:
        connection.execute(statement)
    connection.commit()
    return connection


def insert_run(catalog_path: Path, meta: ShotMeta, record_dir: Path) -> None:
    """Insert one processed run. Duplicate shot_id/run_id pairs are rejected."""
    connection = connect_catalog(catalog_path)
    try:
        connection.execute(
            """
            INSERT INTO shots (
                shot_id, run_id, schema_version, pipeline_version, git_sha, git_dirty,
                source_type, player_name, fps, frame_count, camera_notes,
                quality_flags, labels, created_at, record_dir
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta.shot_id,
                meta.run_id,
                meta.schema_version,
                meta.pipeline_version,
                meta.git_sha,
                int(meta.git_dirty),
                meta.source_type,
                meta.player_name,
                meta.fps,
                meta.frame_count,
                meta.camera_notes,
                json.dumps(list(meta.quality_flags)),
                json.dumps(meta.labels),
                meta.created_at,
                str(record_dir),
            ),
        )
        connection.commit()
    finally:
        connection.close()


def latest_run_id(catalog_path: Path, shot_id: str) -> str:
    """Return the newest run_id for a shot_id."""
    if not catalog_path.is_file():
        raise FileNotFoundError(f"no catalog entry for shot_id={shot_id}")
    connection = connect_catalog(catalog_path)
    try:
        row = connection.execute(
            """
            SELECT run_id FROM shots
            WHERE shot_id = ?
            ORDER BY created_at DESC, run_id DESC
            LIMIT 1
            """,
            (shot_id,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise FileNotFoundError(f"no catalog entry for shot_id={shot_id}")
    return str(row["run_id"])


def query_shots(
    catalog_path: Path,
    shot_id: str | None = None,
    player_name: str | None = None,
    source_type: str | None = None,
) -> list[CatalogRow]:
    """Return catalog rows matching the optional filters."""
    if not catalog_path.is_file():
        return []
    clauses: list[str] = []
    params: list[object] = []
    if shot_id is not None:
        clauses.append("shot_id = ?")
        params.append(shot_id)
    if player_name is not None:
        clauses.append("player_name = ?")
        params.append(player_name)
    if source_type is not None:
        clauses.append("source_type = ?")
        params.append(source_type)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    connection = connect_catalog(catalog_path)
    try:
        rows = connection.execute(
            f"SELECT * FROM shots {where} ORDER BY created_at ASC, run_id ASC",
            params,
        ).fetchall()
    finally:
        connection.close()
    return [_row_to_catalog(row) for row in rows]


def _row_to_catalog(row: sqlite3.Row) -> CatalogRow:
    flags = json.loads(row["quality_flags"])
    labels = json.loads(row["labels"])
    player_name = row["player_name"]
    return CatalogRow(
        shot_id=str(row["shot_id"]),
        run_id=str(row["run_id"]),
        schema_version=int(row["schema_version"]),
        pipeline_version=str(row["pipeline_version"]),
        source_type=str(row["source_type"]),
        player_name=None if player_name is None else str(player_name),
        fps=float(row["fps"]),
        frame_count=int(row["frame_count"]),
        quality_flags=tuple(str(flag) for flag in flags),
        labels={str(key): str(value) for key, value in labels.items()},
        created_at=str(row["created_at"]),
        record_dir=str(row["record_dir"]),
    )
