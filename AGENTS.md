# AGENTS.md

House rules for humans and coding agents working on HoopVision.

Start with [docs/harness.md](docs/harness.md) for the agent loop, ports, fixture vs live, and Windows notes. Pipeline shape lives in [docs/architecture.md](docs/architecture.md). Shot records live in [docs/schema.md](docs/schema.md).

## Repo layout

```
src/hoop_vision/
  ingest/      # download, shooter lock, crop metadata
  pose/        # RTMW3D extraction, smoothing, overlay
  shot/        # dip / set / release detection, kinematic features
  match/       # NBA library, Base/Upper motion match, DTW
  library/     # inbox scan, sidecar, hash ledger, batch ingest
  data/        # shot schema, catalog, loaders, export
  app/         # Jumpshot Creator pipeline and view helpers (UI in web/)
  api/         # FastAPI HTTP API
  versioning/  # schema, pipeline, model, and run version helpers
  qa/          # visual metrics, contact sheets, PASS/FAIL reports
  harness/     # agent doctor, verify, and live-eval helpers
scripts/       # thin CLIs — parse args and call the package only
web/           # Next.js product UI (proxies /api/* to FastAPI)
tests/         # unit and QA tests
docs/          # architecture, schema, harness, changelog
docker/        # CPU test, GPU API, and web images
data/
  raw/         # source videos (gitignored)
  processed/   # per-shot record folders (gitignored arrays)
  library/     # NBA reference clips (gitignored)
  inbox/       # licensed local clips + sidecars (gitignored)
  catalog/     # shots.sqlite index (gitignored when populated)
  models/      # downloaded weights (gitignored)
```

Pipeline logic lives in `src/hoop_vision/`. Harness logic lives in `src/hoop_vision/harness/`. Do not put CV, matching, or harness logic in `scripts/`.

## Commands

```bash
uv sync
uv run python scripts/doctor.py
uv run python scripts/verify.py
uv run pytest
uv run ruff check
uv run ruff format --check
uv run python scripts/run_qa.py
uv run python scripts/run_live_eval.py
uv run python scripts/run_api.py
cd web && pnpm dev
cd web && pnpm exec playwright test
docker compose -f compose.test.yml run --rm test
docker compose -f compose.app.yml up -d
docker compose -f compose.app.yml up -d --force-recreate
```

`scripts/doctor.py`, `scripts/verify.py`, and `scripts/run_live_eval.py` are the harness entrypoints. Synthetic `scripts/run_qa.py` writes the agent-readable QA report under `artifacts/qa/<run_id>/`. Live eval is optional and local. Compose start/recreate, ports, and `.env` loading are in [docs/harness.md](docs/harness.md) and [docs/deploy.md](docs/deploy.md).

GitHub PRs merge on CPU CI: `uv sync`, Ruff, pytest, plus the web job (Vitest, tsc, ESLint, Next build, Playwright). GPU/live eval is not a merge blocker.

## Data contracts

Each processed shot is a versioned record keyed by stable `shot_id`. Folder walking is not the API. Full field lists are in [docs/schema.md](docs/schema.md).

| Artifact | Role |
|----------|------|
| `meta.json` | `schema_version`, `pipeline_version`, `git_sha`, model IDs/hashes, source type, fps, quality flags |
| `pose.npz` | Fixed layout: `keypoints_3d [T,J,3]`, `keypoints_2d [T,J,2]`, `scores [T,J]`, timestamps; raw and smoothed joints |
| `shot.json` | Phase frames, Base/Upper features, match result when available |

Catalog: `data/catalog/shots.sqlite` indexes records by `shot_id`, player, source, date, quality, and labels.

Reprocessing the same `shot_id` creates a new run. Never overwrite a previous result in place.

Match **Base** and **Upper Release** on shooting motion, not body ratios.

Package version (`hoop_vision.__version__`, currently `0.11.1`) and `PIPELINE_VERSION` (currently `0.5.0`) are separate stamps. `SCHEMA_VERSION` is integer `1`.

## Done means

1. `uv run python scripts/verify.py` passes.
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

See `.cursor/rules/` for always-on reminders. Project skills: `.cursor/skills/verify-hoopvision/` and `.cursor/skills/live-eval/`.
