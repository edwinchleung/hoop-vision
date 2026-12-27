"""Parse CLI args and extract RTMW3D pose inside the shooter crop."""

from __future__ import annotations

import argparse
from pathlib import Path

from hoop_vision.pose.extract import pose_weights_path, run_pose_extraction


def parse_args() -> argparse.Namespace:
    """Parse video, crop run ids, and optional output roots."""
    parser = argparse.ArgumentParser(description="Extract RTMW3D pose inside the shooter ROI.")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--shot-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-type", required=True, choices=("broadcast", "phone"))
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--catalog-path", type=Path, default=None)
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--player-name", default=None)
    return parser.parse_args()


def main() -> None:
    """Extract pose when video and weights exist; otherwise print SKIP."""
    args = parse_args()
    if args.video is None or not args.video.is_file():
        print("SKIP")
        raise SystemExit(0)
    if not pose_weights_path(args.model_root).is_file():
        print("SKIP")
        raise SystemExit(0)
    record = run_pose_extraction(
        args.video,
        args.shot_id,
        args.run_id,
        source_type=args.source_type,
        processed_root=args.processed_root,
        catalog_path=args.catalog_path,
        model_root=args.model_root,
        player_name=args.player_name,
    )
    print(record.record_dir)


if __name__ == "__main__":
    main()
