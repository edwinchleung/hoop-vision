import { describe, expect, it } from "vitest";

import { formatFeatureValue } from "@/lib/format-feature-value";

describe("formatFeatureValue", () => {
  it("keeps three-decimal formatting for scalar numbers", () => {
    expect(formatFeatureValue(0.1)).toBe("0.100");
    expect(formatFeatureValue(1)).toBe("1.000");
  });

  it("formats booleans and strings as before", () => {
    expect(formatFeatureValue(true)).toBe("true");
    expect(formatFeatureValue(false)).toBe("false");
    expect(formatFeatureValue("sidestep")).toBe("sidestep");
  });

  it("summarizes numeric arrays with a short preview", () => {
    const curve = [
      0.123456789, 0.234567891, 0.345678912, 0.456789123, 0.567891234,
    ];
    expect(formatFeatureValue(curve)).toBe(
      "5 samples: 0.123, 0.235, 0.346, …",
    );
  });

  it("lists every sample when the array is short", () => {
    expect(formatFeatureValue([0.5, 1])).toBe("2 samples: 0.500, 1.000");
    expect(formatFeatureValue([0.25])).toBe("1 sample: 0.250");
    expect(formatFeatureValue([])).toBe("0 samples");
  });
});
