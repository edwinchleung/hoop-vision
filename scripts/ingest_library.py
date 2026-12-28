"""Parse CLI args and ingest licensed jumpshot clips from a local inbox."""

from __future__ import annotations

import argparse
from pathlib import Path

from hoop_vision.library.ingest import ingest_inbox


def parse_args() -> argparse.Namespace:
    """Parse inbox, library, catalog, and report path overrides."""
    parser = argparse.ArgumentParser(
        description="Ingest licensed jumpshot clips from a local inbox."
    )
    parser.add_argument("--inbox-root", type=Path, default=None)
    parser.add_argument("--library-root", type=Path, default=None)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--catalog-path", type=Path, default=None)
    parser.add_argument("--report-root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run inbox ingest and print the report path (and library index if written)."""
    args = parse_args()
    report = ingest_inbox(
        inbox_root=args.inbox_root,
        library_root=args.library_root,
        processed_root=args.processed_root,
        catalog_path=args.catalog_path,
        report_root=args.report_root,
    )
    print(report.report_path)
    if report.library_index_path is not None:
        print(report.library_index_path)


if __name__ == "__main__":
    main()
