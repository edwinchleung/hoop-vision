import { describe, expect, it } from "vitest";

import {
  FIXTURE_UPLOAD_RESULT,
  StatusSchema,
  UploadResultSchema,
} from "@/lib/contracts";
import { matchArraysDifferFromUser } from "@/lib/match-playback";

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

describe("UploadResultSchema", () => {
  it("accepts a fixture-like payload", () => {
    const result = UploadResultSchema.safeParse(FIXTURE_UPLOAD_RESULT);
    expect(result.success).toBe(true);
    expect(
      matchArraysDifferFromUser(
        FIXTURE_UPLOAD_RESULT.keypoints_2d,
        FIXTURE_UPLOAD_RESULT.match_keypoints_2d!,
      ),
    ).toBe(true);
  });

  it("rejects a missing match block", () => {
    const result = UploadResultSchema.safeParse({
      ...FIXTURE_UPLOAD_RESULT,
      match: undefined,
    });
    expect(result.success).toBe(false);
  });
});