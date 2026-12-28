# Deploy

The GPU image runs FastAPI; the browser hits the Next.js `web` image, which proxies `/api/*` to the API. Config comes from environment variables. Secrets stay out of the images; copy `.env.example` to `.env` and never commit `.env`. Compose loads `.env`. Host `scripts/run_api.py` does not; export variables in the shell for local FastAPI.

| Variable | Role | Local default |
|----------|------|----------------|
| `HOOP_DATA_ROOT` | Shot data root | `data` on the host; `/data` in the GPU container |
| `HOOP_MODEL_ROOT` | Model / weight cache | `data/models` on the host; `/models` in the GPU container |
| `HOOP_DEVICE` | Inference device | code default `cpu` when unset; `.env.example` and compose GPU stack use `cuda` |
| `HOOP_PORT` | Web listen port (published to the host) | `8501` |
| `HOOP_API_URL` | FastAPI base URL (set in compose for `web`: `http://api:8000`) | `http://127.0.0.1:8000` for local `pnpm dev` |
| `HOOP_UI_FIXTURE` | Fixture UI without full library/weights | unset (live processing); only exact `1` enables fixture |

## CPU test image

`docker/Dockerfile.cpu` is Python 3.13 slim with uv. It installs the locked project (including dev tools) and stays CPU-only.

```bash
docker compose -f compose.test.yml run --rm test
```

That builds the CPU image and runs Ruff plus pytest.

## GPU API image

`docker/Dockerfile.gpu` uses an NVIDIA CUDA 12.9 cuDNN runtime base, installs runtime project dependencies with `uv sync --frozen --no-dev`, then replaces CPU `onnxruntime` with CUDA 12 `onnxruntime-gpu` so `HOOP_DEVICE=cuda` can run pose on the GPU. CPU CI stays on the lockfile CPU runtime. The image default command starts FastAPI:

```text
python scripts/run_api.py --host 0.0.0.0 --port 8000
```

The API binds `0.0.0.0:8000` inside the container. Port `8000` is **not** published to the host. Playwright is not installed in the GPU image. OpenCV runtime libraries (`libxcb1`, `libgl1`, `libglib2.0-0`) stay in the image.

## Web image

`docker/Dockerfile.web` builds the Next.js app (Node 24, pnpm) and serves it on `HOOP_PORT` at `0.0.0.0`. UI-only changes rebuild only `web`; rebuild `api` after GPU Dockerfile or Python dependency changes.

## Compose app stack

`compose.app.yml` defines:

- **`api`**: GPU image, NVIDIA GPU, mounts `./src`, `./scripts`, `./data`, and `./data/models`. Forwards `HOOP_UI_FIXTURE`, `HOOP_DEVICE`, `HOOP_DATA_ROOT`, `HOOP_MODEL_ROOT`.
- **`web`**: Next.js image, publishes `HOOP_PORT`, sets `HOOP_API_URL=http://api:8000`, depends on `api`.

Compose health-checks the **`web`** service at `http://127.0.0.1:${HOOP_PORT}/api/health` (Next proxies FastAPI `/health`). A healthy response body is `ok`.

GPU access needs the NVIDIA Container Toolkit and the Docker `nvidia` runtime. Compose requests the GPU with `driver: nvidia` (and `gpus: all`).

### Start, stop, status, recreate

From the repo root in PowerShell:

```powershell
Copy-Item .env.example .env
.\scripts\deploy_local.ps1 start
.\scripts\deploy_local.ps1 status
.\scripts\deploy_local.ps1 recreate
.\scripts\deploy_local.ps1 stop
```

`start` brings up `api` and `web`, mounts `./src` and `./scripts` on `api` for local edits, and runs in the background. After changing `HOOP_UI_FIXTURE` or `HOOP_DEVICE` in `.env`, run `.\scripts\deploy_local.ps1 recreate` so containers pick up the new values. Rebuild after dependency or Dockerfile changes with `docker compose -f compose.app.yml build` (or `up --build`). UI-only edits need `docker compose -f compose.app.yml build web`. Equivalent Compose commands:

```bash
docker compose -f compose.app.yml up -d
docker compose -f compose.app.yml up -d --force-recreate
docker compose -f compose.app.yml ps
docker compose -f compose.app.yml down
```

Open `http://localhost:8501` after the `web` container is healthy. Confirm the stack with:

```bash
curl --fail http://127.0.0.1:${HOOP_PORT:-8501}/api/health
```

### Local dev without Docker

```bash
uv run python scripts/run_api.py
cd web && pnpm dev
```

Local Next listens on port `3000`; local FastAPI listens on port `8000`. Requires Node 24. The host API does not load `.env`. Set `HOOP_UI_FIXTURE=1` in the shell to open the fixture UI without NBA clips or model weights. Only the exact value `1` enables fixture mode. `HOOP_DEVICE` defaults to `cpu` in code unless set. Live upload processing needs local weights under `HOOP_MODEL_ROOT` (`basketball-players.pt`, `basketball-ball.pt`, `rtmw3d-x.onnx`) and `library.json` under the data library root (`data/library/library.json` on the host, `/data/library/library.json` in the container). See `docs/models.md`.

### Library builder

On the host (repo root, default `HOOP_DATA_ROOT=data` in `.env`):

```bash
uv run python scripts/build_library.py
```

In the running GPU container, `HOOP_DATA_ROOT` is already `/data` (see `docker/Dockerfile.gpu` and `compose.app.yml`). Rebuild the motion library without extra path flags:

```bash
docker compose -f compose.app.yml exec api python scripts/build_library.py
```

That reads `/data/library/manifest.json`, writes `/data/library/library.json`, and catalogs clips under `/data/processed` and `/data/catalog/shots.sqlite`. Override roots with `--library-root`, `--processed-root`, or `--catalog-path` when needed.

A full manifest run loads the player detector and pose model once, reuses them for each clip, and skips ball inference on phone clips (broadcast clips still use the ball model during lock). See `docs/models.md`.

If a host has no NVIDIA runtime, the GPU compose file will not start `api` with a GPU. Use a CUDA-capable machine, or wait for cloud deploy.

## Cloud

Cloud deploy uses the GPU API image and the web image plus environment variables (`HOOP_DATA_ROOT`, `HOOP_MODEL_ROOT`, `HOOP_DEVICE`, `HOOP_PORT`, `HOOP_API_URL`) and mounted or attached data and model storage. This repository does not provision a cloud host, VM, or domain.