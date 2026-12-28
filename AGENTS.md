# AGENTS.md

House rules for humans and coding agents working on HoopVision.

## Repo layout

```
src/hoop_vision/
  ingest/      # download, shooter lock, crop metadata
  pose/        # RTMW3D extraction, smoothing, overlay
  shot/        # dip / set / release detection, kinematic features
  match/       # NBA library, Base/Upper motion match, DTW
  data/        # shot schema, catalog, loaders, export
  app/         # Streamlit Jumpshot Creator (retiring Task 7)
  api/         # FastAPI HTTP API
  versioning/  # schema, pipeline, model, and run version helpers
  qa/          # visual metrics, contact sheets, PASS/FAIL reports
scripts/       # thin CLIs — parse args and call the package only
web/           # Next.js product UI (proxies /api/* to FastAPI)
tests/         # unit and QA tests
docs/          # architecture, schema, changelog
docker/        # CPU test, GPU API, and web images
data/
  raw/         # source videos (gitignored)
  processed/   # per-shot record folders (gitignored arrays)
  library/     # NBA reference clips (gitignored)
  catalog/     # shots.sqlite index (gitignored when populated)
  models/      # downloaded weights (gitignored)
```

Pipeline logic lives in `src/hoop_vision/`. Do not put CV or matching logic in `scripts/`.

## Commands

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
uv run python scripts/run_qa.py
uv run python scripts/run_api.py
cd web && pnpm dev
uv run streamlit run src/hoop_vision/app/main.py
docker compose -f compose.test.yml run --rm test
docker compose -f compose.app.yml up -d
```

Docker compose test runs CPU CI; `compose.app.yml` runs GPU FastAPI (`api`) plus Next.js (`web`) on `HOOP_PORT`. Compose health-checks `GET /api/health` on `web`. Rebuild `api` after GPU Dockerfile or Python dependency changes; rebuild `web` for UI-only edits. Mounts `./src` and `./scripts` on `api`. Streamlit stays in the repo until Task 7 but is not the compose default. Playwright UI checks still target Streamlit (Task 7). CPU CI runs `uv sync`, Ruff, and pytest on every PR. GPU pose eval writes an agent-readable QA report locally.

## Data contracts

Each processed shot is a versioned record keyed by stable `shot_id`. Folder walking is not the API.

| Artifact | Role |
|----------|------|
| `meta.json` | `schema_version`, `pipeline_version`, `git_sha`, model IDs/hashes, source type, fps, quality flags |
| `pose.npz` | Fixed layout: `keypoints_3d [T,J,3]`, `keypoints_2d [T,J,2]`, `scores [T,J]`, timestamps; raw and smoothed joints |
| `shot.json` | Phase frames, Base/Upper features, match result when available |

Catalog: `data/catalog/shots.sqlite` indexes records by `shot_id`, player, source, date, quality, and labels.

Reprocessing the same `shot_id` creates a new run. Never overwrite a previous result in place.

Match **Base** and **Upper Release** on shooting motion, not body ratios.

## Done means

1. `uv run pytest` passes.
2. Quality review passes (see slop list below).
3. No out-of-scope files, dead code, or speculative abstractions.
4. Public functions are typed with short docstrings.
5. Schema changes include a version bump and migration or explicit skip path.

Passing tests alone is not enough.

## Slop reject list

Review fails if the diff contains any of:

- Unused code or imports
- Duplicate logic (copy-paste helpers across modules)
- Vague names (`data`, `process`, `handle`)
- Oversized files or god modules
- Missing types on public functions
- Leftover debug (`print`, `# debug`, commented-out blocks)
- Extra unrequested code, wrappers, or factories
- Giant scripts (logic belongs in the package)
- Bare `except:` or `except Exception:` without re-raise
- Speculative hooks, config flags, or abstractions the task did not need
- Notebooks, placeholder TODOs, or July 2026 script restores

## Global constraints

- Rebuild from scratch. Do not restore old scripts.
- Never commit videos, weights, `.npz` dumps, secrets, or SQLite catalogs with real records.
- Config via environment variables (local Docker and later cloud share images).
- Visual acceptance uses numeric metrics and contact sheets — not human video review.
- Work on `feat/`, `fix/`, or `chore/` branches. Conventional Commits. No force-push to `main`.
- Execute implementation plans with **subagent-driven development**: fresh implementer per task, per-task spec and quality review, fix Critical/Important findings before the next task, whole-branch review after the last task, one Conventional Commit per completed task.

See `.cursor/rules/` for always-on reminders.