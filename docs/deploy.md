# Deploy

The same GPU image runs on this PC and later in the cloud. Config comes from environment variables. Secrets stay out of the images; copy `.env.example` to `.env` and never commit `.env`.

| Variable | Role | Local default |
|----------|------|----------------|
| `HOOP_DATA_ROOT` | Shot data root | `data` on the host; `/data` in the GPU container |
| `HOOP_MODEL_ROOT` | Model / weight cache | `data/models` on the host; `/models` in the GPU container |
| `HOOP_DEVICE` | Inference device | `cuda` |
| `HOOP_PORT` | App listen port | `8501` |
| `HOOP_UI_FIXTURE` | Fixture Jumpshot Creator UI | unset (live processing) |

## CPU test image

`docker/Dockerfile.cpu` is Python 3.13 slim with uv. It installs the locked project (including dev tools) and stays CPU-only.

```bash
docker compose -f compose.test.yml run --rm test
```

That builds the CPU image and runs Ruff plus pytest.

## GPU app image

`docker/Dockerfile.gpu` uses an NVIDIA CUDA 12.9 cuDNN runtime base, installs runtime project dependencies with `uv sync --frozen --no-dev` (including Streamlit), then replaces CPU `onnxruntime` with CUDA 12 `onnxruntime-gpu` so `HOOP_DEVICE=cuda` can run pose on the GPU. CPU CI stays on the lockfile CPU runtime. The image starts the Jumpshot Creator:

```text
streamlit run src/hoop_vision/app/main.py --server.port=${HOOP_PORT} --server.address=0.0.0.0
```

The process binds `0.0.0.0` on `HOOP_PORT` (default `8501`). Playwright is not installed in the GPU image. OpenCV runtime libraries (`libxcb1`, `libgl1`, `libglib2.0-0`) stay in the image.

`compose.app.yml` builds that image, requests the NVIDIA GPU, publishes `HOOP_PORT`, and mounts `./data` at `/data` plus `./data/models` at `/models`. Compose health-checks Streamlit at `http://127.0.0.1:${HOOP_PORT}/_stcore/health`. A healthy response body is `ok`.

GPU access needs the NVIDIA Container Toolkit and the Docker `nvidia` runtime. Compose requests the GPU with `driver: nvidia` (and `gpus: all`).

### Start, stop, status

From the repo root in PowerShell:

```powershell
Copy-Item .env.example .env
.\scripts\deploy_local.ps1 start
.\scripts\deploy_local.ps1 status
.\scripts\deploy_local.ps1 stop
```

`start` reuses the existing GPU image (Compose builds only if the image is missing), mounts `./src` for local source edits, and runs the container in the background. Rebuild after dependency or Dockerfile changes with `docker compose -f compose.app.yml build` or `up --build`. Equivalent Compose commands:

```bash
docker compose -f compose.app.yml up -d
docker compose -f compose.app.yml ps
docker compose -f compose.app.yml down
```

Open `http://localhost:8501` after the container is healthy. Confirm Streamlit with:

```bash
curl --fail http://127.0.0.1:${HOOP_PORT:-8501}/_stcore/health
```

Set `HOOP_UI_FIXTURE=1` in `.env` or the shell to open the fixture UI without NBA clips or model weights. Live upload processing needs local weights under `HOOP_MODEL_ROOT` (`basketball-players.pt`, `basketball-ball.pt`, `rtmw3d-x.onnx`) and `library.json` under the data library root (`data/library/library.json` on the host, `/data/library/library.json` in the container). See `docs/models.md`.

### Library builder

On the host (repo root, default `HOOP_DATA_ROOT=data` in `.env`):

```bash
uv run python scripts/build_library.py
```

In the running GPU container, `HOOP_DATA_ROOT` is already `/data` (see `docker/Dockerfile.gpu` and `compose.app.yml`). Rebuild the motion library without extra path flags:

```bash
docker compose -f compose.app.yml exec app python scripts/build_library.py
```

That reads `/data/library/manifest.json`, writes `/data/library/library.json`, and catalogs clips under `/data/processed` and `/data/catalog/shots.sqlite`. Override roots with `--library-root`, `--processed-root`, or `--catalog-path` when needed.

A full manifest run loads the player detector and pose model once, reuses them for each clip, and skips ball inference on phone clips (broadcast clips still use the ball model during lock). See `docs/models.md`.

If a host has no NVIDIA runtime, the GPU compose file will not start the container with a GPU. Use a CUDA-capable machine, or wait for cloud deploy.

## Cloud

Cloud deploy uses this same GPU image plus environment variables (`HOOP_DATA_ROOT`, `HOOP_MODEL_ROOT`, `HOOP_DEVICE`, `HOOP_PORT`) and mounted or attached data and model storage. This repository does not provision a cloud host, VM, or domain.
