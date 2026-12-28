# HoopVision

NBA 2K-inspired 3D shooting form analyzer and composite matching system.

Upload a phone or broadcast jumpshot in the Streamlit Jumpshot Creator. The pipeline locks the shooter, crops the ROI, extracts RTMW3D-X pose, detects dip / set / release, and matches Base and Upper Release independently against the NBA motion library.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
uv run python scripts/run_qa.py
```

Playwright UI checks run with pytest after Chromium is installed:

```bash
uv run playwright install chromium
```

## App

Local dev (Next.js + FastAPI):

```bash
uv run python scripts/run_api.py
cd web && pnpm dev
```

Streamlit Jumpshot Creator remains available until Task 7:

```bash
uv run streamlit run src/hoop_vision/app/main.py
```

Set `HOOP_UI_FIXTURE=1` to open the fixture UI without NBA clips or model weights. Live processing needs detector weights, `rtmw3d-x.onnx`, and `data/library/library.json`. Build the library from `data/library/manifest.json` with:

```bash
uv run python scripts/build_library.py
```

With the default layout, library clips live under `data/library`, processed shots under `data/processed`, and the SQLite catalog at `data/catalog/shots.sqlite`. Set `HOOP_DATA_ROOT` (for example `data` on the host) so the app and `build_library.py` use the same roots. Optional flags `--library-root`, `--processed-root`, and `--catalog-path` override that env var.

See `docs/models.md` and `docs/deploy.md`.

## Docker

CPU tests:

```bash
docker compose -f compose.test.yml run --rm test
```

GPU API + Next.js web:

```bash
docker compose -f compose.app.yml up -d
```

Compose runs FastAPI on the GPU (`api`) and Next.js on `HOOP_PORT` (`web`). Mounts `./src` and `./scripts` on `api` for local iteration. Rebuild `api` after GPU Dockerfile or Python dependency changes; rebuild only `web` for UI edits. Run `docker compose -f compose.app.yml build` (or `up --build`) when images are missing or stale.
