# Architecture

HoopVision turns a jumpshot clip into a versioned shot record, then serves that record to the Next.js UI through FastAPI.

## Pipeline

```
lock → crop → RTMW3D → dip/set/release → Base/Upper DTW → FastAPI → Next /api/*
```

1. **Lock** (`ingest/`): detect players with basketball-tuned YOLO, track with ByteTrack or local BoT-SORT+ReID, then fuse click, jersey, and team-color cues so the same shooter stays locked through crossovers and ID swaps. Multi-player clips need a click or jersey; single-player clips lock without cues. Optional `track.json` stores boxes plus identity metadata.
2. **Crop** (`ingest/`): stabilize a shooter ROI from the lock.
3. **RTMW3D** (`pose/`): extract COCO-17 3D/2D joints on the crop, then smooth.
4. **Phases** (`shot/`): detect dip, set, and release and compute kinematic features.
5. **Match** (`match/`): compare Base and Upper Release motion to the NBA library with DTW. Matching uses shooting motion, not body ratios.
6. **HTTP** (`api/`): FastAPI serves health, status, uploads, catalog, pose, and shot payloads.
7. **UI** (`web/`): Next.js App Router pages call this app's `/api/*` routes; those handlers proxy to FastAPI. Creator uploads accept optional jersey number and a click-frame scrubber so users pick the shooter on a preview frame.

`app/` holds Jumpshot Creator pipeline and view helpers used by the API. `data/` loads and catalogs versioned records. `qa/` writes numeric visual reports and contact sheets. `versioning/` stamps `schema_version`, `pipeline_version`, model IDs/hashes, `git_sha`, and `run_id`. `harness/` holds agent doctor, verify, and live-eval helpers; thin CLIs live in `scripts/`.

## Library ingest

Reference clips can be added from the Library page clip editor or from the inbox CLI (`scripts/ingest_library.py`). The editor uploads a highlight, scans camera cuts with `POST /library/scene-cuts`, opens a scene, takes a shooter click inside that scene, and proposes attempt ranges for that scene with `POST /library/propose-clips`, then range-ingests the kept clips with `POST /library/ingest`. Live camera cuts use PySceneDetect `AdaptiveDetector` with a flash-return filter that keeps similar-court highlight-to-highlight hard cuts. A dropped flash no longer hides a following hard cut. A dropped flash still keeps a following same-camera similar-court hard cut, including MAD near 32. Analysis frames are downscaled to about 256 px; every source frame is still decoded and counted, with no frame skip. A measured long-reel scan of 121,319 frames at 1280x720 and 59.94 fps finished in 1675.50 s / 27.92 min / 72.4 fps, about 1.54x versus the previous ~43 min / 47 fps baseline. Zero false cuts on pans and flashes remains the requirement. A rare dissolve may still be missed. Find shots still poses every frame of the opened scene and returns scene-local joints; the Library editor draws a separate `Shooter skeleton` box synced to the player. Timing is a cheap inspect, live cuts decode the highlight once, range reads seek, and Find shots reuses YOLO and RTMW3D across jobs. Library decode streams frames, so a 40-minute source does not require holding every frame in RAM. Source highlights longer than 40 minutes are rejected. `library/` cuts each kept range into the inbox and runs the inbox ingest, which rebuilds `library.json` from accepted ledger records. The page follows scene-cut, propose, and ingest jobs. Scene-cuts, library ingest, propose, and Creator uploads share one work slot. HoopVision does not download footage. See [library-ingest.md](library-ingest.md).

## Records

Each processed shot is `data/processed/{shot_id}/{run_id}/` with `meta.json`, `pose.npz`, and `shot.json`. Reprocessing the same `shot_id` writes a new `run_id`. See [schema.md](schema.md).

## Runtime

Local host: FastAPI on port `8000`, Next.js on port `3000`. Compose publishes the web app on `HOOP_PORT` (default `8501`) and keeps API port `8000` inside the stack. The browser talks only to Next `/api/*`.

Fixture UI (`HOOP_UI_FIXTURE=1`) skips live lock/pose/library for Creator uploads. Library ingest in fixture mode writes synthetic shots for the uploaded clips into the configured data root and rebuilds its `library.json`, so manual fixture ingest should use a separate `HOOP_DATA_ROOT`. Live processing needs detector weights, `rtmw3d-x.onnx`, and `data/library/library.json`. See [harness.md](harness.md) and [models.md](models.md).
