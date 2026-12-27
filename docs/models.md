# Detector weights

Broadcast shooter lock uses basketball-tuned detectors. Place the files under `HOOP_MODEL_ROOT` (default `data/models`):

| File | Role |
|------|------|
| `basketball-players.pt` | Person / player detector |
| `basketball-ball.pt` | Ball detector |

`load_basketball_detector` raises `FileNotFoundError` naming the expected path when either file is missing. Weights are local only: the loader does not download them, and `.pt` files stay out of git.

COCO `sports ball` is not the ball model. Use `basketball-ball.pt`.

Inside the GPU container, compose mounts models at `/models`; set `HOOP_MODEL_ROOT=/models`.
