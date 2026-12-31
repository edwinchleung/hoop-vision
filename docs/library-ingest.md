# Library inbox ingest

The Library page clip editor takes a local highlight (up to 40 minutes), proposes shot ranges, and writes trimmed inbox clips. Library decode streams frames, so a 40-minute source does not require holding every frame in RAM. Timing is a cheap open/first-frame/metadata inspect. Live camera cuts decode the highlight once. Analysis frames are downscaled to about 256 px; every source frame is still decoded and counted, with no frame skip. Range reads seek. Find shots reuses YOLO and RTMW3D across jobs. The CLI still ingests owned or clearly reusable **pre-trimmed** jumpshot clips from a local inbox. Do not download NBA, YouTube, or other third-party highlight footage.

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

The Library page (`/library`) is a highlight clip editor. Each submit covers one player and one active source highlight. Submit a separate batch for each player. License is not required.

Shared fields follow the sidecar rules above, except the web form does not take `player_id`:

- **Player name** is required. The server derives **Player ID** from the name: reuse a library player whose name matches after case-insensitive, whitespace-collapsed compare, otherwise slug the name (`Stephen Curry` → `stephen-curry`). If that slug is taken by a different name, append `-2`, `-3`, ….
- **Source URL** or **Provenance**: fill at least one.
- **Source type** (`broadcast` or `phone`) and **Shooting side** (`right` or `left`).

The CLI still reads `player_id` from each sidecar and inbox folder. Source highlights longer than 40 minutes are rejected. Timing opens the file, reads fps and size, decodes the first frame, and uses the metadata frame count when that count is trustworthy. Live camera cuts stream the highlight once through the detector. Find shots, range cuts, and ingest seek to the needed frames and stream only that span. Decode still avoids loading the full clip into memory.

Web flow:

1. Upload a highlight. The page runs a camera-cut scan (`POST /library/scene-cuts`, polled at `GET /library/scene-cuts/{job_id}`). Live cuts use PySceneDetect `AdaptiveDetector` (HSV/luma content score and rolling-average threshold), about 1 second minimum scene length from fps, and a flash-return filter that keeps similar-court highlight-to-highlight hard cuts. A dropped flash no longer hides a following hard cut. A dropped flash still keeps a following same-camera similar-court hard cut, including MAD near 32. Analysis frames are downscaled to about 256 px; every source frame is still decoded and counted, with no frame skip. A measured long-reel scan of 121,319 frames at 1280x720 and 59.94 fps finished in 1692.53 s / 28.21 min / 71.7 fps, about 1.52x versus the previous ~43 min / 47 fps baseline. Zero false cuts on pans and flashes is the requirement; a rare dissolve may be missed rather than splitting a play on a pan or flash.
2. Open a scene from the camera-cut list, click the shooter on a frame inside that scene, then **Find shots** in that scene only (`POST /library/propose-clips` via `/api/library/propose-clips`, polled at `GET /library/propose-clips/{job_id}`). Find shots still locks and poses every frame of the opened scene. The propose result includes `scene_start`, scene-local `keypoints_2d`, and `scores`. The Library editor draws a separate `Shooter skeleton` box synced to the player. Find shots does not write `pose.npz`.
3. Adjust proposed ranges, or add a clip by hand. Click the shooter on a frame inside every kept range. Jersey number and team color stay optional per clip.
4. **Ingest clips** posts `POST /library/ingest` with one source file and a `ranges` JSON array. The job cuts each kept range, remaps `click_frame` into the trimmed clip, writes one inbox pair per range, and runs inbox ingest.

Invalid input returns `400`. Camera-cut scans, propose, and ingest share one work slot with Creator uploads, so a submit while another job holds the slot returns `409`.

When a stem is already taken, the job adds a numeric suffix. Each web submit runs ingest over the whole inbox, so other pending or failed inbox clips can be processed too, and earlier clips can appear as `skipped`. The page polls `GET /library/ingest/{job_id}` and shows the per-clip outcomes.

A successful ingest rebuilds `library.json` from accepted ledger records only and refreshes the player list. After a clean ingest the editor clears the active source.

In fixture mode (`HOOP_UI_FIXTURE=1`), the camera-cut scan returns one whole-source scene when the clip has at least 3 frames (otherwise `scenes` is empty). Find shots in an opened scene returns one synthetic range covering that scene when the scene span has at least 3 frames, plus synthetic scene-local pose for the `Shooter skeleton` box. Fixture ingest processes only the clips from the current upload and stores synthetic shots. Those shots still go into the configured data root, and the ingest rebuilds that root's `library.json`. Use a separate `HOOP_DATA_ROOT` for manual fixture ingest.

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
