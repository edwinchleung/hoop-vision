"""Parse CLI args and run CI-parity verify gates."""

from __future__ import annotations

import argparse
from pathlib import Path

from hoop_vision.harness.verify import DEFAULT_OUTPUT_ROOT, format_summary, run_verify


def parse_args() -> argparse.Namespace:
    """Parse verify flags and the artifact directory."""
    parser = argparse.ArgumentParser(description="Run HoopVision CI-parity verify gates.")
    parser.add_argument("--skip-e2e", action="store_true", help="Skip Playwright.")
    parser.add_argument("--live", action="store_true", help="Run live eval when doctor is ready.")
    parser.add_argument(
        "--docker", action="store_true", help="Also run the CPU compose test image."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    """Run verify gates, print a summary, and exit on a failed required gate."""
    args = parse_args()
    report = run_verify(
        output_root=args.output_root,
        skip_e2e=args.skip_e2e,
        live=args.live,
        docker=args.docker,
    )
    print(format_summary(report))
    raise SystemExit(report.exit_code)


if __name__ == "__main__":
    main()
