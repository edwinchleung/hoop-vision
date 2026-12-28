# Testing

CPU CI runs `uv sync`, Ruff, and pytest. The Next.js app runs Vitest, ESLint, TypeScript (`tsc`), Next build, and Playwright in a separate CI job on Node 24. Visual QA is numeric: agents read `report.json` and do not need a video player.

The local done-means gate is `uv run python scripts/verify.py`. See [harness.md](harness.md).

## Unit and QA tests

```bash
uv run pytest
```

`tests/test_qa_metrics.py` checks metric math, a passing synthetic fixture, a failing synthetic fixture, and that each run writes `report.json`.

## Synthetic visual QA

```bash
uv run python scripts/run_qa.py
```

This synthetic command is the agent-readable QA report. Live GPU eval is optional and local (`uv run python scripts/run_live_eval.py`); it is not a merge blocker.

The default fixture is a stable synthetic lock and pose run and should print `PASS`. Use `--fixture bad` for the teleport / ID-switch case, which should print `FAIL`.

Each run writes:

```
artifacts/qa/<run_id>/report.json
artifacts/qa/<run_id>/contact_sheet.png
```

## Reading the verdict

Open `artifacts/qa/<run_id>/report.json`. The verdict is `passed`. The file also lists `metrics`, `thresholds`, and `failures`.

Inspect `contact_sheet.png` only when `passed` is false. The numeric report is the verdict.

## Next.js unit tests

Requires Node 24.

```bash
cd web
pnpm install
pnpm test
pnpm exec tsc --noEmit
pnpm lint
pnpm build
```

## Playwright (Next.js Creator)

Playwright starts its own FastAPI with `HOOP_UI_FIXTURE=1` and a temp `HOOP_DATA_ROOT`, plus Next.js with `HOOP_API_URL` pointing at that API. Stop any other `web/` `next dev` first: Next holds a lock, and Playwright fails if another Next holds it. Tests cover fixture Creator results, History and Library pages, click-to-lock upload coordinates, and a golden screenshot of the Creator result page.

Screenshots are written to `artifacts/ui/<run_id>/creator-result.png` and compared with `web/e2e/goldens/creator-result.png`. Mean absolute RGB difference must be at most `12.0` on a 0-255 scale. Mismatched dimensions fail; the golden is not resized.

Windows:

```bash
cd web
pnpm exec playwright install chromium
pnpm exec playwright test
```

Linux/CI:

```bash
cd web
pnpm exec playwright install --with-deps chromium
pnpm exec playwright test
```

Python tests in `tests/test_app_smoke.py` exercise view helpers and fixture uploads. API contract tests live in `tests/test_api.py`.
