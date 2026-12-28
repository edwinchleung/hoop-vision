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

  it("scales in-bounds sequences to fill the canvas with margin", () => {
    const canvasSize = 160;
    const margin = 8;
    const keypoints = [
      [
        [10, 12],
        [40, 88],
        [120, 140],
      ],
    ];
    const fitted = fitKeypointsToCanvas(keypoints, canvasSize, margin);
    const joints = fitted[0];
    const xs = joints.map((joint) => joint[0]);
    const ys = joints.map((joint) => joint[1]);
    expect(Math.min(...xs)).toBeCloseTo(margin);
    expect(Math.min(...ys)).toBeCloseTo(margin);
    expect(Math.max(...xs)).toBeLessThanOrEqual(canvasSize - margin);
    expect(Math.max(...ys)).toBeCloseTo(canvasSize - margin);
    expect(allJointsInsideCanvas(fitted, canvasSize)).toBe(true);
    expect(fitted).not.toEqual(keypoints);
  });

  it("keeps in-bounds joints inside a larger pane canvas", () => {
    const canvasSize = 360;
    const margin = 8;
    const keypoints = [
      [
        [36, 24],
        [80, 90],
        [124, 148],
      ],
    ];
    const fitted = fitKeypointsToCanvas(keypoints, canvasSize, margin);
    const joints = fitted[0];
    const xs = joints.map((joint) => joint[0]);
    const ys = joints.map((joint) => joint[1]);
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(margin);
    expect(Math.min(...ys)).toBeCloseTo(margin);
    expect(Math.max(...ys)).toBeCloseTo(canvasSize - margin);
    expect(allJointsInsideCanvas(fitted, canvasSize)).toBe(true);
  });
});
