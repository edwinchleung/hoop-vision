# Library inbox ingest

Ingest owned, licensed, or clearly reusable **pre-trimmed** jumpshot clips from a local inbox. Full-game segmentation and automatic player ID are later stages. Do not download NBA, YouTube, or other third-party highlight footage.

## Layout

```
data/inbox/{player_id}/{clip_stem}.mp4
data/inbox/{player_id}/{clip_stem}.json
```

Honor `HOOP_DATA_ROOT`: inbox is `{HOOP_DATA_ROOT}/inbox` when set, else `data/inbox`. Library output remains `resolve_library_root()` (`data/library` or `{HOOP_DATA_ROOT}/library`). Files placed directly in the inbox root (not inside a `{player_id}` folder) are not scanned.

## Sidecar

Required JSON object fields:

| Field | Rule |
| ---- | ---- |
| `player_id` | Non-empty string; must match the inbox folder name |
| `player_name` | Non-empty string |
| `source_type` | `phone` or `broadcast` |
| `shooting_side` | `right` or `left` |
| `license` | Non-empty string |
| provenance | `source_url` **or** `provenance` (at least one non-empty string) |

Optional lock cues (same semantics as Creator and library manifest entries):

| Field | Rule |
| ---- | ---- |
| `jersey_number` | int `0`–`99` |
| `click_x`, `click_y` | float pixel coordinates on the clip |
| `click_frame` | int frame index for the click (defaults to `0`) |
| `team_color` | `home`, `away`, or `#RRGGBB` hex |

Clips with multiple visible players and no click or jersey fail lock during processing (recorded as **failed** or **rejected**, not a batch abort). Single-player clips process without cues.

Missing video, missing sidecar, invalid sidecar, or `player_id` mismatch is an isolated **reject**. It does not abort the batch.

## Command

```bash
uv run python scripts/ingest_library.py
```

Optional path overrides (same idea as `scripts/build_library.py`): `--inbox-root`, `--library-root`, `--processed-root`, `--catalog-path`, `--report-root`.

The CLI prints the report path, then the library index path if `library.json` was written. Exit non-zero only for setup failures. A missing inbox root is an empty scan. Isolated clip failures stay in the report.

`scripts/build_library.py` still builds `library.json` from the six-clip manifest.

## Resume

Each clip is keyed by a content hash of the video and sidecar (when present) plus the current `PIPELINE_VERSION`. The ledger lives at `{library_root}/ingest-ledger.json` and is gitignored.

| Ledger status | Next run |
| ---- | ---- |
| `accepted` | Skip only when the stored `shot_id` / `run_id` still loads; otherwise retry |
| `rejected` | Skip until the hash or pipeline version changes (QC / invalid input) |
| `failed` | Retry (unexpected processing error) |

An empty inbox, or an ingest with no accepted ledger rows for this pipeline version, does not rewrite `library.json` (a manifest-built index stays in place). A successful ingest with accepted ledger rows rebuilds `library.json` from the ledger only; it does not merge players from a previous manifest build.

GPU detector and RTMW3D load once per process, then each remaining clip is locked, posed, and analyzed through `process_library_clip`. Accept only when the loaded record has non-empty Base and Upper features.

## Outputs

- `artifacts/library_ingest/<run_id>/report.json` — accepted, rejected, skipped, and failed counts plus per-clip outcomes
- `data/library/library.json` — rebuilt from **all** accepted ledger records for the current pipeline version that still load (resume must not drop earlier players). The write is atomic. Unloadable accepted rows are listed on `report.json`. If every accepted row fails to load, the index is rewritten as `{"players": []}`.

Matching still collapses many accepted shots per `player_id` into one median Base and Upper signature.
