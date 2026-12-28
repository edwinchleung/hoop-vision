import { describe, expect, it } from "vitest";

import {
  allJointsInsideCanvas,
  fitKeypointsToCanvas,
  poseFitMargin,
  poseJointRadius,
} from "@/lib/pose-canvas";

function jointsStayInsideWithRadius(
  keypoints: number[][][],
  canvasSize: number,
  radius: number,
): boolean {
  for (const frame of keypoints) {
    for (const joint of frame) {
      const x = joint[0];
      const y = joint[1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        continue;
      }
      if (
        x - radius < 0 ||
        y - radius < 0 ||
        x + radius > canvasSize ||
        y + radius > canvasSize
      ) {
        return false;
      }
    }
  }
  return true;
}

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
    expect(Math.min(...ys)).toBeCloseTo(margin);
    expect(Math.max(...ys)).toBeCloseTo(canvasSize - margin);
    expect(Math.min(...xs)).toBeGreaterThan(margin);
    expect(Math.max(...xs)).toBeLessThan(canvasSize - margin);
    expect((Math.min(...xs) + Math.max(...xs)) / 2).toBeCloseTo(canvasSize / 2);
    expect(allJointsInsideCanvas(fitted, canvasSize)).toBe(true);
    expect(fitted).not.toEqual(keypoints);
  });

  it("centers leftover space on the shorter axis", () => {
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
    expect(Math.min(...ys)).toBeCloseTo(margin);
    expect(Math.max(...ys)).toBeCloseTo(canvasSize - margin);
    expect(Math.min(...xs)).toBeGreaterThan(margin);
    expect(Math.max(...xs)).toBeLessThan(canvasSize - margin);
    expect((Math.min(...xs) + Math.max(...xs)) / 2).toBeCloseTo(canvasSize / 2);
    expect(allJointsInsideCanvas(fitted, canvasSize)).toBe(true);
  });

  it("keeps joint markers inside a wide History canvas", () => {
    const canvasSize = 976;
    const radius = poseJointRadius(canvasSize);
    const margin = poseFitMargin(canvasSize);
    expect(margin).toBeGreaterThanOrEqual(Math.ceil(radius) + 8);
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
    expect(Math.min(...ys)).toBeCloseTo(margin);
    expect(Math.max(...ys)).toBeCloseTo(canvasSize - margin);
    expect((Math.min(...xs) + Math.max(...xs)) / 2).toBeCloseTo(canvasSize / 2);
    expect(allJointsInsideCanvas(fitted, canvasSize)).toBe(true);
    expect(jointsStayInsideWithRadius(fitted, canvasSize, radius)).toBe(true);
  });
});
