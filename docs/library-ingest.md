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
| provenance | `source_url` **or** `provenance` (at least one non-empty string) |

Older sidecars that still include `license` remain valid. New writes omit `license`.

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

## Web

The Library page (`/library`) has an **Add clips** form that writes the same inbox layout and runs the same ingest as the CLI. Each submit covers one player and can batch one or more `.mp4` files. Submit a separate batch for each player.

Shared fields for the batch follow the sidecar rules above:

- **Player name** is required. The server derives **Player ID** from the name: reuse a library player whose name matches after case-insensitive, whitespace-collapsed compare, otherwise slug the name (`Stephen Curry` → `stephen-curry`). If that slug is taken by a different name, append `-2`, `-3`, ….
- **Source URL** or **Provenance**: fill at least one.
- **Source type** (`broadcast` or `phone`) and **Shooting side** (`right` or `left`).

The CLI still reads `player_id` from each sidecar and inbox folder.

Each clip has optional lock cues: a click on a preview frame, a jersey number, and a team color. If a clip's preview fails, the clip can still be ingested without a click. Multi-player clips still need a click or jersey to lock.

Submitting sends `POST /library/ingest` to FastAPI through the Next `/api/library/ingest` proxy. The request carries the repeated `files`, the shared fields, and a `clips` JSON array of per-clip cues in the same order. Invalid input returns `400`. Ingest shares one work slot with Creator uploads, so a submit while either is running returns `409`.

The job writes each clip and its sidecar under `{inbox}/{player_id}/` and then runs the inbox ingest. When a stem is already taken, the job adds a numeric suffix. A retry of the same video for the same player and filename stem replaces that video's `failed` or `rejected` inbox pair in place.

Each web submit runs ingest over the whole inbox, so other pending or failed inbox clips can be processed too, and earlier clips can appear as `skipped`. The page polls `GET /library/ingest/{job_id}` and shows the per-clip outcomes. The result's `uploaded_statuses` lists the outcome of each uploaded clip in upload order.

A successful ingest rebuilds `library.json` from accepted ledger records only and refreshes the player list. The form clears clips that were `accepted` or `skipped`. Clips that were `failed` or `rejected` stay selected with their cues so you can correct them and submit again. A `rejected` clip resubmitted without changes is `skipped` on the next run.

In fixture mode (`HOOP_UI_FIXTURE=1`), the job processes only the clips from the current upload and stores synthetic shots. Those shots still go into the configured data root, and the ingest rebuilds that root's `library.json`. Use a separate `HOOP_DATA_ROOT` for manual fixture ingest.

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
