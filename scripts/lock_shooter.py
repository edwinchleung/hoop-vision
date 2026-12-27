"""Parse CLI args and write padded shooter crop boxes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hoop_vision.ingest.crop import (
    crop_shooter_boxes,
    person_boxes_from_xyxy,
    save_crop_sidecar,
)


def parse_args() -> argparse.Namespace:
    """Parse locked boxes, frame size, and output ids."""
    parser = argparse.ArgumentParser(description="Pad and stabilize locked shooter boxes.")
    parser.add_argument("--boxes-json", type=Path, required=True)
    parser.add_argument("--frame-width", type=int, required=True)
    parser.add_argument("--frame-height", type=int, required=True)
    parser.add_argument("--shot-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--processed-root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Crop locked shooter boxes and print the crop.json path."""
    args = parse_args()
    shooter_boxes = person_boxes_from_xyxy(
        json.loads(args.boxes_json.read_text(encoding="utf-8"))
    )
    crop_boxes = crop_shooter_boxes(
        shooter_boxes,
        frame_width=args.frame_width,
        frame_height=args.frame_height,
    )
    path = save_crop_sidecar(
        args.shot_id,
        args.run_id,
        shooter_boxes,
        crop_boxes,
        frame_width=args.frame_width,
        frame_height=args.frame_height,
        processed_root=args.processed_root,
    )
    print(path)


if __name__ == "__main__":
    main()
