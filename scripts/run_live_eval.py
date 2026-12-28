"""Parse CLI args and run optional local live jumpshot eval."""

from __future__ import annotations

import argparse
from pathlib import Path

from hoop_vision.harness.live_eval import DEFAULT_OUTPUT_ROOT, format_summary, run_live_eval


def parse_args() -> argparse.Namespace:
    """Parse the live-eval artifact directory."""
    parser = argparse.ArgumentParser(description="Run optional local HoopVision live eval.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    """Run live eval, print a summary, and exit on failure."""
    args = parse_args()
    report = run_live_eval(output_root=args.output_root)
    print(format_summary(report))
    raise SystemExit(report.exit_code)


if __name__ == "__main__":
    main()
