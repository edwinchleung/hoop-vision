"""Write a minimal readable MP4 for Playwright lock-preview tests."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    out = Path(sys.argv[1])
    writer = cv2.VideoWriter(
        str(out),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (320, 240),
    )
    for index in range(8):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:] = (20 + index * 8, 40, 80)
        writer.write(frame)
    writer.release()


if __name__ == "__main__":
    main()
