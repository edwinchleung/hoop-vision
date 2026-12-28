---
name: live-eval
description: Runs optional local HoopVision live eval on data/raw/test-jumpshot.mp4. Use when doctor reports live eval ready and a real jumpshot should be processed. Skip when the clip, weights, or library.json is missing. Refuse fixture mode.
---

# Live eval

Optional local check that processes a real jumpshot. GitHub PRs still merge on CPU CI.

## When to use

- After verify passes, when `uv run python scripts/doctor.py` reports live eval ready
- When validating live lock, pose, phases, and library match on this machine

## When to skip or refuse

- Skip (do not fail the CPU loop) when `data/raw/test-jumpshot.mp4`, detector/pose weights, or `data/library/library.json` is missing
- Refuse to run when `HOOP_UI_FIXTURE=1`. Fixture mode is not live eval
- Do not commit the test clip or any other media

## Steps

1. Confirm fixture mode is off (`HOOP_UI_FIXTURE` is not exactly `"1"`).
2. Run `uv run python scripts/run_live_eval.py` from the repo root.
3. Read `artifacts/live_eval/<run_id>/report.json`. Missing clip/weights/library writes `status: skipped` and exits 0.
4. Never commit `data/raw/test-jumpshot.mp4`.

Default clip: `data/raw/test-jumpshot.mp4`. Details: [docs/harness.md](../../../docs/harness.md).
