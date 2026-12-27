# Testing

CPU CI runs `uv sync`, Ruff, and pytest. Visual QA is numeric: agents read `report.json` and do not need a video player.

## Unit and QA tests

```bash
uv run pytest
```

`tests/test_qa_metrics.py` checks metric math, a passing synthetic fixture, a failing synthetic fixture, and that each run writes `report.json`.

## Synthetic visual QA

```bash
uv run python scripts/run_qa.py
```

The default fixture is a stable synthetic lock and pose run and should print `PASS`. Use `--fixture bad` for the teleport / ID-switch case, which should print `FAIL`.

Each run writes:

```
artifacts/qa/<run_id>/report.json
artifacts/qa/<run_id>/contact_sheet.png
```

## Reading the verdict

Open `artifacts/qa/<run_id>/report.json`. The verdict is `passed`. The file also lists `metrics`, `thresholds`, and `failures`.

Inspect `contact_sheet.png` only when `passed` is false. The numeric report is the verdict.
