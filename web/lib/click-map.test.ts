import { describe, expect, it } from "vitest";

import {
  mapDisplayClickToNatural,
  mapNaturalToDisplayPercent,
} from "@/lib/click-map";

describe("mapDisplayClickToNatural", () => {
  it("maps a centered click through letterboxing to natural pixels", () => {
    const naturalWidth = 1920;
    const naturalHeight = 1080;
    const rect = { left: 0, top: 0, width: 480, height: 480 };
    const scale = Math.min(rect.width / naturalWidth, rect.height / naturalHeight);
    const drawnWidth = naturalWidth * scale;
    const drawnHeight = naturalHeight * scale;
    const offsetX = (rect.width - drawnWidth) / 2;
    const offsetY = (rect.height - drawnHeight) / 2;

    const point = mapDisplayClickToNatural(
      rect.left + offsetX + drawnWidth / 2,
      rect.top + offsetY + drawnHeight / 2,
      { rect, naturalWidth, naturalHeight },
    );

    expect(point).not.toBeNull();
    expect(point?.x).toBeCloseTo(naturalWidth / 2, 4);
    expect(point?.y).toBeCloseTo(naturalHeight / 2, 4);
  });

  it("returns null for clicks outside the drawn image", () => {
    const point = mapDisplayClickToNatural(0, 0, {
      rect: { left: 100, top: 100, width: 200, height: 200 },
      naturalWidth: 400,
      naturalHeight: 400,
    });
    expect(point).toBeNull();
  });
});

describe("mapNaturalToDisplayPercent", () => {
  it("round-trips the image center", () => {
    const naturalWidth = 800;
    const naturalHeight = 600;
    const displayWidth = 320;
    const displayHeight = 320;
    const percent = mapNaturalToDisplayPercent(
      naturalWidth / 2,
      naturalHeight / 2,
      { naturalWidth, naturalHeight, displayWidth, displayHeight },
    );
    expect(percent?.leftPercent).toBeCloseTo(50, 1);
    expect(percent?.topPercent).toBeCloseTo(50, 1);
  });
});