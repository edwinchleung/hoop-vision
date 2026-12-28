---
name: verify-hoopvision
description: Runs HoopVision doctor and verify, then reads artifacts/verify/<run_id>/report.json. Use when checking the environment, claiming work is done, or reproducing CI-parity gates (Ruff, pytest, web, Playwright, synthetic QA).
---

# Verify HoopVision

Doctor the machine, run the verify CLI, and treat `artifacts/verify/<run_id>/report.json` as the verdict.

## When to use

- Before or after a code change
- When asked whether the tree is ready to commit or merge
- When CPU CI, Playwright, or synthetic QA needs a local replay

## Steps

1. From the repo root: `uv run python scripts/doctor.py`.
2. Run `uv run python scripts/verify.py`. Use `--skip-e2e` only for a faster inner loop; full verify is required before done.
3. Open the latest `artifacts/verify/<run_id>/report.json`. The run failed if any required gate failed.
4. If a gate failed, fix the cause and re-run verify. Do not scrape terminal color.

`--live` runs optional live eval after CPU gates when doctor reports ready. `--docker` also runs the CPU compose test image. Details: [docs/harness.md](../../../docs/harness.md).

## Notes

- Synthetic QA is `uv run python scripts/run_qa.py`; verify already includes it.
- Playwright starts its own fixture servers. Stop other `web/` `next dev` processes first.
- Live GPU eval is optional and local. It is not a GitHub merge blocker.
