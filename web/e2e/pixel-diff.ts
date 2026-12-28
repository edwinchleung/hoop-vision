import { readFileSync } from "node:fs";

import { PNG } from "pngjs";

const PIXEL_DIFF_THRESHOLD = 12.0;

/** Mean absolute RGB difference on a 0–255 scale (golden must match dimensions). */
export function meanAbsDiffPng(actualPath: string, goldenPath: string): number {
  const actual = PNG.sync.read(readFileSync(actualPath));
  const golden = PNG.sync.read(readFileSync(goldenPath));
  if (actual.width !== golden.width || actual.height !== golden.height) {
    throw new Error(
      `screenshot ${actual.width}x${actual.height} does not match golden ${golden.width}x${golden.height}`,
    );
  }
  const pixels = actual.width * actual.height;
  let total = 0;
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    const index = pixel * 4;
    total += Math.abs(actual.data[index] - golden.data[index]);
    total += Math.abs(actual.data[index + 1] - golden.data[index + 1]);
    total += Math.abs(actual.data[index + 2] - golden.data[index + 2]);
  }
  return total / (pixels * 3);
}

export { PIXEL_DIFF_THRESHOLD };