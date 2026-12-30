# HoopVision

NBA 2K-inspired 3D shooting form analyzer and composite matching system.

Upload a phone or broadcast jumpshot in the Next.js Jumpshot Creator. The pipeline locks the shooter, crops the ROI, extracts RTMW3D-X pose, detects dip / set / release, and matches Base and Upper Release independently against the NBA motion library.

Agent entrypoint: [AGENTS.md](AGENTS.md). Loop, ports, and fixture vs live: [docs/harness.md](docs/harness.md). Pipeline: [docs/architecture.md](docs/architecture.md).

## Development

Requires Node **24** (see `.nvmrc` and `web/package.json` `engines`) and pnpm 9.15.0.

```bash
uv sync
uv run python scripts/doctor.py
uv run python scripts/verify.py
uv run pytest
uv run ruff check
uv run ruff format --check
uv run python scripts/run_qa.py
```

`scripts/verify.py` is the done-means gate. Synthetic `scripts/run_qa.py` is the agent-readable visual QA. Optional live eval: `uv run python scripts/run_live_eval.py`.

## App

Local dev (Next.js + FastAPI):

```bash
uv run python scripts/run_api.py
cd web && pnpm dev
```

Host FastAPI listens on port `8000`. Local Next listens on port `3000`. The host API does not load `.env`; export variables in the shell. Compose loads `.env`.

Next.js Playwright checks (fixture Creator, History, Library):

```bash
cd web
pnpm exec playwright install chromium
pnpm exec playwright test
```

On Linux/CI, use `pnpm exec playwright install --with-deps chromium`. Playwright starts its own fixture servers; stop any other `web/` `next dev` first.

Set `HOOP_UI_FIXTURE=1` to open the fixture UI without NBA clips or model weights. Only the exact value `1` enables fixture mode. Live processing needs detector weights, `rtmw3d-x.onnx`, and `data/library/library.json`. `HOOP_DEVICE` defaults to `cpu` in code unless set. Build the library from `data/library/manifest.json` with:

```bash
uv run python scripts/build_library.py
```

Add reference clips from the Library page highlight clip editor: enter a player name, upload a highlight, wait for camera cuts, open a scene, click the shooter, Find shots in that scene, adjust ranges, and ingest. Or place clips and sidecars in the inbox and run `uv run python scripts/ingest_library.py`. See [docs/library-ingest.md](docs/library-ingest.md).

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

Compose runs FastAPI on the GPU (`api`) and Next.js on `HOOP_PORT` (default `8501`) (`web`). Mounts `./src` and `./scripts` on `api` for local iteration. Recreate after `.env` fixture or device changes: `docker compose -f compose.app.yml up -d --force-recreate`. Rebuild `api` after GPU Dockerfile or Python dependency changes; rebuild only `web` for UI edits. Run `docker compose -f compose.app.yml build` (or `up --build`) when images are missing or stale.
