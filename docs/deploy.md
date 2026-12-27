# Deploy

The same images run on this PC and later in the cloud. Config comes from environment variables. Secrets stay out of the images; copy `.env.example` to `.env` and never commit `.env`.

| Variable | Role | Local default |
|----------|------|----------------|
| `HOOP_DATA_ROOT` | Shot data root | `data` on the host; `/data` in the GPU container |
| `HOOP_MODEL_ROOT` | Model / weight cache | `data/models` on the host; `/models` in the GPU container |
| `HOOP_DEVICE` | Inference device | `cuda` |
| `HOOP_PORT` | App listen port | `8501` |

## CPU test image

`docker/Dockerfile.cpu` is Python 3.13 slim with uv. It installs the locked project (including dev tools) and stays CPU-only.

```bash
docker compose -f compose.test.yml run --rm test
```

That builds the CPU image and runs Ruff plus pytest.

## GPU app image

`docker/Dockerfile.gpu` uses an NVIDIA CUDA runtime base, installs project dependencies, and currently starts a placeholder health server on `HOOP_PORT`. Streamlit is wired in a later task.

`compose.app.yml` builds that image, publishes `HOOP_PORT`, and mounts `./data` at `/data` plus `./data/models` at `/models`.

GPU access needs the NVIDIA Container Toolkit and the Docker `nvidia` runtime. Compose requests the GPU with `driver: nvidia` (and `gpus: all`).

```bash
cp .env.example .env
docker compose -f compose.app.yml up --build
```

Open `http://localhost:8501` for the placeholder ready response.

If a host has no NVIDIA runtime, the GPU compose file will not start the container with a GPU. Use a CUDA-capable machine, or wait for cloud deploy.

## Cloud

Cloud deploy uses this same GPU image plus environment variables (`HOOP_DATA_ROOT`, `HOOP_MODEL_ROOT`, `HOOP_DEVICE`, `HOOP_PORT`) and mounted or attached data and model storage. This task does not provision a cloud host.
