"""Parse CLI args and print PASS or FAIL for synthetic visual QA."""

from __future__ import annotations

import argparse
from pathlib import Path

from hoop_vision.qa.evaluate import DEFAULT_OUTPUT_ROOT, evaluate_synthetic_run
from hoop_vision.qa.fixtures import bad_run, good_run


def parse_args() -> argparse.Namespace:
    """Parse fixture name and artifact directory."""
    parser = argparse.ArgumentParser(description="Run synthetic visual QA.")
    parser.add_argument("--fixture", choices=("good", "bad"), default="good")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    """Evaluate the selected fixture and print PASS or FAIL."""
    args = parse_args()
    run = good_run() if args.fixture == "good" else bad_run()
    report = evaluate_synthetic_run(run, output_root=args.output_root)
    print("PASS" if report.passed else "FAIL")
    raise SystemExit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
