import { describe, expect, it } from "vitest";

import {
  allJointsInsideCanvas,
  fitKeypointsToCanvas,
} from "@/lib/pose-canvas";

describe("fitKeypointsToCanvas", () => {
  it("keeps scaled joints inside the canvas bounds", () => {
    const canvasSize = 160;
    const keypoints = [
      [
        [500, 10],
        [900, 300],
        [1200, 800],
      ],
    ];
    const fitted = fitKeypointsToCanvas(keypoints, canvasSize);
    expect(allJointsInsideCanvas(fitted, canvasSize)).toBe(true);
  });

  it("leaves in-bounds sequences unchanged", () => {
    const canvasSize = 160;
    const keypoints = [
      [
        [10, 12],
        [40, 88],
        [120, 140],
      ],
    ];
    const fitted = fitKeypointsToCanvas(keypoints, canvasSize);
    expect(fitted).toEqual(keypoints);
  });
});