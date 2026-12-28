# Model weights

Place local files under `HOOP_MODEL_ROOT` (default `data/models`). Loaders do not download missing weights. `.pt` and `.onnx` files stay out of git.

## Detector weights

Broadcast shooter lock uses basketball-tuned detectors:

| File | Role |
|------|------|
| `basketball-players.pt` | Person / player detector |
| `basketball-ball.pt` | Ball detector |

`load_basketball_detector` raises `FileNotFoundError` naming the expected path when either file is missing.

COCO `sports ball` is not the ball model. Use `basketball-ball.pt`.

### Shooter lock by source

Phone clips run the player detector only (`detect_people_frame`); the ball model is not inferred per frame. Broadcast shooter lock runs both player and ball detectors on every frame.

`load_basketball_detector` still requires both weight files on disk even when a run only locks phone clips.

A library manifest build loads the detector bundle and RTMW3D-X once and reuses those instances for every clip.

## Tracking and identity weights

Player tracking uses Ultralytics ByteTrack by default. When `player-reid.onnx` is present under `HOOP_MODEL_ROOT`, lock runs BoT-SORT with that local ReID model for appearance-assisted track IDs.

| File | Role |
|------|------|
| `player-reid.onnx` | Optional ReID appearance model for BoT-SORT |

Loaders never download missing weights. Without `player-reid.onnx`, tracking falls back to built-in ByteTrack (no ReID).

Jersey-assisted identity needs a local jersey detector:

| File | Role |
|------|------|
| `jersey-number.pt` | Jersey YOLO weights (preferred when both exist) |
| `jersey-number.onnx` | Jersey ONNX weights |

`try_load_jersey_reader` returns `None` when neither file is present; jersey-only lock then raises `FileNotFoundError` from `lock_phone_shooter` / `lock_clip`. ONNX is used when `.pt` is absent.

Optional `track.json` `model_hashes` for `reid` and `jersey` may record local identity weight provenance; `meta.json` `model_ids` / `model_hashes` remain detector and pose only (see [schema.md](schema.md)).

## Pose weights

Pose extraction uses RTMW3D-X only inside the T8 shooter crop:

| File | Role |
|------|------|
| `rtmw3d-x.onnx` | RTMW3D-X 3D whole-body pose |

`load_rtmw3d` raises `FileNotFoundError` naming the expected path when the file is missing. `HOOP_DEVICE` selects the ONNX Runtime device (`cpu` or `cuda`). CUDA needs the GPU image, which installs CUDA ONNX Runtime; CPU CI uses the lockfile CPU package.

RTMW3D-X emits 133 COCO-WholeBody joints. HoopVision stores the first 17, which are the COCO-17 body joints in `docs/schema.md` order (nose through right ankle). Joints 17–132 (feet, face, and hands) are dropped.

Inside the GPU container, compose mounts models at `/models`; set `HOOP_MODEL_ROOT=/models`.
