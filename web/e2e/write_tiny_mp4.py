"""Write a minimal browser-playable MP4 for Playwright clip tests."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    out = Path(sys.argv[1])
    writer = cv2.VideoWriter(
        str(out),
        cv2.VideoWriter_fourcc(*"VP90"),
        30.0,
        (320, 240),
    )
    if not writer.isOpened():
        raise SystemExit("VP9 VideoWriter failed to open")
    for index in range(8):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:] = (20 + index * 8, 40, 80)
        writer.write(frame)
    writer.release()


if __name__ == "__main__":
    main()
