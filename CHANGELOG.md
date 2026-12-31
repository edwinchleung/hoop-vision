# Changelog

## 0.11.1 — 2026-12-31

Package version `0.11.1`. Pipeline version remains `0.5.0`. Live Library camera cuts still use PySceneDetect AdaptiveDetector with a flash-return filter, and now keep similar-court highlight-to-highlight hard cuts. A dropped flash no longer hides a following hard cut. A dropped flash still keeps a following same-camera similar-court hard cut, including MAD near 32. Analysis frames are downscaled to about 256 px; every source frame is still decoded and counted, with no frame skip. A measured long-reel scan of 121,319 frames at 1280x720 and 59.94 fps finished in 1692.53 s / 28.21 min / 71.7 fps, about 1.52x versus the previous ~43 min / 47 fps baseline. Zero false cuts on pans and flashes remains the requirement. A rare dissolve may still be missed. HoopVision does not download footage.

## 0.11.0 — 2026-12-30

Package version `0.11.0`. Pipeline version remains `0.5.0`. Live Library camera cuts use PySceneDetect AdaptiveDetector with a flash-return filter so a play stays intact through a pan or flash. Find shots still poses every frame of the opened scene and returns scene-local joints; the Library editor draws a separate Shooter skeleton box synced to the player. Timing is a cheap inspect, live camera cuts decode the highlight once, range reads seek, and Find shots reuses YOLO and RTMW3D across jobs. Source highlights stay capped at 40 minutes. HoopVision does not download footage.

## 0.10.0 — 2026-12-30

Package version `0.10.0`. Pipeline version remains `0.5.0`. The product UI is a forced-dark Dala adaptation: Inter, void canvas, violet primary CTA, saffron labels, shadcn React Aria primitives, BoardUI tables, and Animate UI motion. Creator, History, Library, and Settings keep the same tool-page flows.

## 0.9.0 — 2026-12-30

Package version `0.9.0`. Pipeline version remains `0.5.0`. The Library highlight editor scans camera cuts first, then runs Find shots only inside the opened scene. HoopVision does not download footage.

## 0.8.0 — 2026-12-30

Package version `0.8.0`. Pipeline version remains `0.5.0`. Library source highlights are capped at 40 minutes so longer local reels can be timed, split, and ingested. Decode still streams frames. HoopVision does not download footage.

## 0.7.1 — 2026-12-29

Package version `0.7.1`. Pipeline version remains `0.5.0`. Library timing, Find shots, range cuts, ingest, Creator preview, shooter lock, and pose stream video decode instead of loading every BGR frame into RAM. A 5-minute Library source no longer requires holding the full highlight in memory. Source highlights stay capped at 5 minutes. HoopVision does not download footage.

## 0.7.0 — 2026-12-29

Package version `0.7.0`. Pipeline version remains `0.5.0`. Library ingest derives `player_id` from the player name and no longer requires a license. The Library page is a highlight clip editor: click the shooter, Find shots, adjust ranges, click-lock each clip, and ingest the kept ranges. `POST /library/propose-clips` proposes attempt windows. CLI inbox ingest still takes already-trimmed clips with sidecar `player_id`. Source highlights are capped at 5 minutes. HoopVision does not download footage.

## 0.6.0 — 2026-12-29

Package version `0.6.0`. Pipeline version remains `0.5.0`. The Library page adds an **Add clips** form for uploading one player's licensed `.mp4` clips with sidecar metadata and optional per-clip click, jersey, and team-color cues. `POST /library/ingest` writes the clips to the inbox and runs the existing library ingest, and `GET /library/ingest/{job_id}` reports progress and per-clip outcomes. Library ingest and Creator uploads share one work slot. A successful ingest rebuilds `library.json` from accepted ledger records only.

## 0.5.0 — 2026-12-28

Package version `0.5.0`. Pipeline version `0.5.0`. Shooter lock tracks identity across frames with BoT-SORT or ByteTrack, optional local ReID, jersey reads, team color, and Creator click or jersey cues. Multi-player clips without a click or jersey fail lock; single-player clips still lock without cues. Optional `track.json` fields record jersey, team color, identity uncertainty, and ReID/jersey weight hashes. Visual QA reports `identity_consistency` alongside mean lock IoU.

Inbox ingest for owned or licensed pre-trimmed jumpshot clips (`scripts/ingest_library.py`) ships in this release. Resume skips accepted hashes only when the stored record still loads, and skips rejected hashes until the content or `PIPELINE_VERSION` changes.

## 0.4.0 — 2026-12-28

Package version `0.4.0`. Pipeline version `0.4.0`. Light analysis workspace redesign: tokenized neutrals, one orange accent, and shared UI primitives. Creator results lead with dual playback and full-width canvases. History, Library, and Settings are restyled for the same light workspace.

Agent harness adds doctor, one-command verify, optional local live eval, and never-commit guards. Package version and `PIPELINE_VERSION` remain separate stamps; this release aligns both at `0.4.0`.

## 0.3.0 — Unreleased

Pipeline version `0.3.0`. Next.js product UI (Creator, History, Library, Settings) proxies to FastAPI. Fixture and live upload flows share the HTTP API; dual pose playback uses fixture or library match skeletons aligned to the user timeline. History shows stored Base/Upper match ids; upload jobs report lock/pose/match stages; Creator scrubbers mark dip/set/release when phases are available. Docker compose splits GPU FastAPI (`api`) and Next.js (`web`). Playwright UI goldens and Vitest unit tests live under `web/`; Streamlit Jumpshot Creator is retired.

## 0.2.2 — Unreleased

Pipeline version `0.2.2`. Library builder honors `HOOP_DATA_ROOT` for library, processed, and catalog paths. Clip pose and detector weight hashes live in shared helpers. Library builds load the player detector and RTMW3D-X once per run, reuse them for every manifest clip, and skip ball inference on phone clips. Docker images no longer copy nested weight trees; dependency layers cache before source copy; local GPU `start` does not always rebuild the image.

## 0.2.1 — Unreleased

Pipeline version `0.2.1`. Basketball detectors keep player/ball classes only and merge stacked partial-body player boxes. `scripts/build_library.py` processes a clip manifest into `library.json` and honors `HOOP_DATA_ROOT` for library, processed, and catalog paths.

## 0.2.0 — Unreleased

Pipeline version `0.2.0`. Crop, RTMW3D-X pose, dip/set/release phases, Base/Upper motion features, NBA library matching, Streamlit Jumpshot Creator, visual QA, Docker CPU/GPU images, and Playwright UI checks are in place.

`shot.json` stores phases, Base features, Upper features, and match ids/distances. Schema version stays `1`.

## 0.1.0 — Unreleased

Initial repository scaffold: Python package layout, `uv` workflow, and version smoke test.
