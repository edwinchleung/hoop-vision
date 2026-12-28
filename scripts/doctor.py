"""Parse CLI args and run the environment doctor."""

from __future__ import annotations

import argparse
from pathlib import Path

from hoop_vision.harness.doctor import DEFAULT_OUTPUT_ROOT, format_summary, run_doctor


def parse_args() -> argparse.Namespace:
    """Parse the doctor artifact directory."""
    parser = argparse.ArgumentParser(description="Report HoopVision environment readiness.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    """Run doctor checks, print a summary, and exit on CPU unreadiness."""
    args = parse_args()
    report = run_doctor(output_root=args.output_root)
    print(format_summary(report))
    raise SystemExit(0 if report.cpu_ready else 1)


if __name__ == "__main__":
    main()
