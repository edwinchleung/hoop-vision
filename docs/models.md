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

## Pose weights

Pose extraction uses RTMW3D-X only inside the T8 shooter crop:

| File | Role |
|------|------|
| `rtmw3d-x.onnx` | RTMW3D-X 3D whole-body pose |

`load_rtmw3d` raises `FileNotFoundError` naming the expected path when the file is missing. `HOOP_DEVICE` selects the ONNX Runtime device (`cpu` or `cuda`). CUDA needs the GPU image, which installs CUDA ONNX Runtime; CPU CI uses the lockfile CPU package.

RTMW3D-X emits 133 COCO-WholeBody joints. HoopVision stores the first 17, which are the COCO-17 body joints in `docs/schema.md` order (nose through right ankle). Joints 17–132 (feet, face, and hands) are dropped.

Inside the GPU container, compose mounts models at `/models`; set `HOOP_MODEL_ROOT=/models`.
