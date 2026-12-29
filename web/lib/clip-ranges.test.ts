import { describe, expect, it } from "vitest";

import {
  addClipRange,
  clampRange,
  defaultAddedRange,
  deleteClipRange,
  frameFromTime,
  rangesMissingClick,
  timeFromFrame,
} from "@/lib/clip-ranges";

describe("frameFromTime", () => {
  it("rounds currentTime * fps and clamps to the clip", () => {
    expect(frameFromTime(0, 30, 8)).toBe(0);
    expect(frameFromTime(0.02, 30, 8)).toBe(1);
    expect(frameFromTime(1, 30, 8)).toBe(7);
    expect(frameFromTime(-1, 30, 8)).toBe(0);
  });

  it("returns 0 when fps is not usable", () => {
    expect(frameFromTime(0.5, 0, 8)).toBe(0);
  });
});

describe("timeFromFrame", () => {
  it("seeks to n / fps", () => {
    expect(timeFromFrame(0, 30)).toBe(0);
    expect(timeFromFrame(3, 30)).toBeCloseTo(0.1);
  });
});

describe("clampRange", () => {
  it("keeps 0 <= start <= end < frameCount", () => {
    expect(clampRange(-2, 20, 8)).toEqual({ startFrame: 0, endFrame: 7 });
    expect(clampRange(5, 3, 8)).toEqual({ startFrame: 3, endFrame: 5 });
    expect(clampRange(2, 2, 8)).toEqual({ startFrame: 2, endFrame: 2 });
  });
});

describe("defaultAddedRange", () => {
  it("uses the whole clip when it is shorter than 3 frames", () => {
    expect(defaultAddedRange(0, 2, 30)).toEqual({ startFrame: 0, endFrame: 1 });
    expect(defaultAddedRange(0, 1, 30)).toEqual({ startFrame: 0, endFrame: 0 });
  });

  it("spans current frame through current + round(fps)", () => {
    expect(defaultAddedRange(1, 8, 30)).toEqual({ startFrame: 1, endFrame: 7 });
    expect(defaultAddedRange(0, 90, 30)).toEqual({ startFrame: 0, endFrame: 30 });
    expect(defaultAddedRange(80, 90, 30)).toEqual({ startFrame: 80, endFrame: 89 });
  });
});

describe("addClipRange and deleteClipRange", () => {
  it("appends and removes by id", () => {
    const first = { id: 1, startFrame: 0, endFrame: 3 };
    const second = { id: 2, startFrame: 4, endFrame: 7 };
    expect(addClipRange([first], second)).toEqual([first, second]);
    expect(deleteClipRange([first, second], 1)).toEqual([second]);
  });
});

describe("rangesMissingClick", () => {
  it("flags a range without a shooter click", () => {
    expect(rangesMissingClick([{ click: null }])).toBe(true);
    expect(
      rangesMissingClick([{ click: { x: 10, y: 12, frame: 2 } }]),
    ).toBe(false);
  });
});
