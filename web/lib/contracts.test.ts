import { describe, expect, it } from "vitest";

import { StatusSchema } from "@/lib/contracts";

describe("StatusSchema", () => {
  it("rejects malformed status payloads", () => {
    const result = StatusSchema.safeParse({
      fixture: "yes",
      device: 1,
    });
    expect(result.success).toBe(false);
  });

  it("accepts a valid status payload", () => {
    const result = StatusSchema.safeParse({
      fixture: true,
      device: "cpu",
      data_root: "data",
      model_root: "/models",
      pipeline_version: "0.2.0",
      schema_version: 1,
      models: { players: false, ball: false, pose: false },
      library: false,
    });
    expect(result.success).toBe(true);
  });
});