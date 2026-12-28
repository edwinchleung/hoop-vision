"""Parse CLI args and build library.json from a clip manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from hoop_vision.data.paths import resolve_library_root
from hoop_vision.match.build import build_library

DEFAULT_MANIFEST_NAME = "manifest.json"


def parse_args() -> argparse.Namespace:
    """Parse library root, manifest, and optional catalog paths."""
    parser = argparse.ArgumentParser(description="Process library clips and write library.json.")
    parser.add_argument("--library-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--catalog-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Build the motion library index and print its path."""
    args = parse_args()
    library_root = args.library_root if args.library_root is not None else resolve_library_root()
    manifest = args.manifest if args.manifest is not None else library_root / DEFAULT_MANIFEST_NAME
    path = build_library(
        library_root,
        manifest,
        processed_root=args.processed_root,
        catalog_path=args.catalog_path,
    )
    print(path)


if __name__ == "__main__":
    main()
