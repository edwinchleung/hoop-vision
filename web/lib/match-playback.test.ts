import { describe, expect, it } from "vitest";

import {
  canDrawMatchPose,
  matchArraysDifferFromUser,
} from "@/lib/match-playback";
import { FIXTURE_UPLOAD_RESULT } from "@/lib/contracts";

const userKeypoints = FIXTURE_UPLOAD_RESULT.keypoints_2d;

describe("canDrawMatchPose", () => {
  it("refuses placeholder or missing match arrays", () => {
    expect(
      canDrawMatchPose(
        true,
        userKeypoints,
        FIXTURE_UPLOAD_RESULT.match_scores,
      ),
    ).toBe(false);
    expect(canDrawMatchPose(false, null, null)).toBe(false);
    expect(canDrawMatchPose(false, [], [])).toBe(false);
  });

  it("allows distinct match arrays when placeholder is false", () => {
    expect(
      canDrawMatchPose(
        false,
        FIXTURE_UPLOAD_RESULT.match_keypoints_2d,
        FIXTURE_UPLOAD_RESULT.match_scores,
      ),
    ).toBe(true);
  });
});

describe("matchArraysDifferFromUser", () => {
  it("detects when fixture match joints differ from user joints", () => {
    expect(
      matchArraysDifferFromUser(
        userKeypoints,
        FIXTURE_UPLOAD_RESULT.match_keypoints_2d!,
      ),
    ).toBe(true);
  });

  it("rejects treating identical user joints as match joints", () => {
    expect(matchArraysDifferFromUser(userKeypoints, userKeypoints)).toBe(
      false,
    );
  });
});